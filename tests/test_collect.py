import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from collect import YearNotPublished, collect, fetch_validated, get_json, reject_incomplete, retry_source  # noqa: E402


class SourceRetryTests(unittest.TestCase):
    def test_unpublished_control_total_shape_is_empty(self):
        for group_by, fields in (("", "total"), ("institution,country", "institution,country,total")):
            with patch("collect.urlopen", return_value=BytesIO(b"[[]]")):
                rows = get_json("decisions/poland", {"groupBy": group_by, "fields": fields, "year": 2027}, False)
            self.assertEqual(rows, [])

    def test_partial_new_year_uses_zero_only_for_empty_breakdowns(self):
        year = datetime.now(timezone.utc).year

        def partial_source(endpoint, params, insecure):
            if endpoint.startswith(("decisions/", "applications/")):
                return []
            return [{"total": 7}] if params["groupBy"] == "" else [
                {"institution": 810, "status": 2, "country": 241, "total": 7}]

        with patch("collect.get_json", side_effect=partial_source):
            current = fetch_validated(year, False, {"decisions", "applications"})
        self.assertEqual(current["decisions"], {})
        self.assertEqual(current["applications"], {})
        self.assertEqual(dict(current["statuses"]), {(241, 810, 2): 7})

        with TemporaryDirectory() as directory:
            source = Path(directory) / "snapshots"
            labels = Path(directory) / "dictionaries.json"
            labels.write_text("{}", encoding="utf-8")
            with patch("collect.get_json", side_effect=partial_source), \
                    patch("collect.fetch_dictionaries", return_value={"ready": True}):
                self.assertTrue(collect(year, source=source, dictionaries=labels, retry_minutes=0))
            snapshot = json.loads(next((source / str(year)).glob("*.json")).read_text())
            self.assertEqual(snapshot["totals"], {"decisions": 0, "applications": 0, "statuses": 7})

    def test_all_unpublished_totals_skip_new_current_year(self):
        year = datetime.now(timezone.utc).year
        with TemporaryDirectory() as directory:
            source = Path(directory) / "snapshots"
            labels = Path(directory) / "dictionaries.json"
            labels.write_text("{}", encoding="utf-8")
            with patch("collect.get_json", return_value=[]):
                self.assertFalse(collect(year, source=source, dictionaries=labels, retry_minutes=0))
            self.assertFalse(source.exists())
            self.assertEqual(json.loads(labels.read_text()), {})

    def test_partial_unpublished_totals_remain_an_error(self):
        def control_total(endpoint, params, insecure):
            return [] if endpoint.startswith("decisions/") else [{"total": 1}]

        with patch("collect.get_json", side_effect=control_total):
            with self.assertRaisesRegex(ValueError, "Missing 2027 control totals for: decisions"):
                fetch_validated(2027, False, {"applications"})

    def test_unpublished_past_year_is_not_silently_skipped(self):
        year = datetime.now(timezone.utc).year - 1
        with TemporaryDirectory() as directory:
            source = Path(directory) / "snapshots"
            labels = Path(directory) / "dictionaries.json"
            labels.write_text("{}", encoding="utf-8")
            with patch("collect.fetch_validated", side_effect=YearNotPublished("unpublished")):
                with self.assertRaises(YearNotPublished):
                    collect(year, source=source, dictionaries=labels, retry_minutes=0)
            self.assertFalse(source.exists())

    def test_rejects_catastrophic_drop_before_saving(self):
        previous = {"decisions": {(241, 810, 4, 6): 5000},
                    "applications": {(241, 810, 4): 7000},
                    "statuses": {(241, 810, 2): 9000}}
        incomplete = {**previous, "statuses": {(241, 810, 2): 1200}}
        with self.assertRaisesRegex(ValueError, "statuses total fell"):
            reject_incomplete(previous, incomplete)
        reject_incomplete(previous, {**previous, "applications": {(241, 810, 4): 5000}})

    def test_retries_transient_invalid_response(self):
        elapsed = [0.0]
        delays = []
        attempts = [0]

        def operation():
            attempts[0] += 1
            if attempts[0] < 3:
                raise ValueError("incomplete response")
            return "valid"

        def pause(delay):
            delays.append(delay)
            elapsed[0] += delay

        result = retry_source(operation, 1, clock=lambda: elapsed[0], pause=pause)
        self.assertEqual(result, "valid")
        self.assertEqual(attempts[0], 3)
        self.assertEqual(delays, [2, 4])

    def test_stops_after_retry_window_and_keeps_snapshot_untouched(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "snapshots"
            labels = Path(directory) / "dictionaries.json"
            labels.write_text(json.dumps({"institutions": []}), encoding="utf-8")
            with patch("collect.fetch_validated", side_effect=ValueError("bad source")):
                with self.assertRaisesRegex(RuntimeError, "still invalid"):
                    collect(2026, source=source, dictionaries=labels, retry_minutes=0)
            self.assertFalse(source.exists())
            self.assertEqual(json.loads(labels.read_text()), {"institutions": []})

    def test_permanent_http_error_is_not_retried(self):
        attempts = [0]
        error = HTTPError("https://migracje.gov.pl/", 404, "missing", {}, BytesIO())

        def operation():
            attempts[0] += 1
            raise error

        try:
            with self.assertRaises(HTTPError):
                retry_source(operation, 1)
        finally:
            error.close()
        self.assertEqual(attempts[0], 1)

    def test_retries_server_error(self):
        attempts = [0]
        error = HTTPError("https://migracje.gov.pl/", 503, "unavailable", {}, BytesIO())

        def operation():
            attempts[0] += 1
            if attempts[0] == 1:
                raise error
            return "valid"

        elapsed = [0]

        def pause(delay):
            elapsed[0] += delay

        try:
            result = retry_source(operation, 1, clock=lambda: elapsed[0], pause=pause)
        finally:
            error.close()
        self.assertEqual(result, "valid")
        self.assertEqual(attempts[0], 2)

    def test_saves_snapshot_only_after_complete_source_read(self):
        year = datetime.now(timezone.utc).year
        current = {
            "decisions": {(241, 810, 4, 6): 3},
            "applications": {(241, 810, 4): 5},
            "statuses": {(241, 810, 2): 7},
        }
        with TemporaryDirectory() as directory:
            source = Path(directory) / "snapshots"
            labels = Path(directory) / "dictionaries.json"
            labels.write_text("{}", encoding="utf-8")
            with patch("collect.fetch_validated", return_value=current), \
                    patch("collect.fetch_dictionaries", return_value={"ready": True}):
                self.assertTrue(collect(year, source=source, dictionaries=labels, retry_minutes=0))
            files = list(source.glob(f"{year}/*.json"))
            self.assertEqual(len(files), 1)
            self.assertEqual(json.loads(files[0].read_text())["totals"],
                             {"decisions": 3, "applications": 5, "statuses": 7})
            self.assertEqual(json.loads(labels.read_text()), {"ready": True})

    def test_rejects_inconsistent_application_total(self):
        totals = {"decisions": 3, "applications": 5, "statuses": 7}

        def get_json(endpoint, params, insecure):
            return [{"total": totals[endpoint.split("/")[0]]}]

        def fetch_metric(metric, year, insecure, allow_empty=False):
            count = totals[metric] - (1 if metric == "applications" else 0)
            return {(241, 810, 4): count}

        with patch("collect.get_json", side_effect=get_json), patch("collect.fetch_metric", side_effect=fetch_metric):
            with self.assertRaisesRegex(ValueError, "applications breakdown"):
                fetch_validated(2026, False)


if __name__ == "__main__":
    unittest.main()
