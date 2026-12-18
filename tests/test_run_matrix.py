"""
Tests for experiments/run_matrix.py's pure (instance,method,seed)-bookkeeping
logic. No Gurobi, no subprocess -- _load_existing_keys only ever reads a
JSONL file.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from aggregate import append_jsonl  # noqa: E402
from run_matrix import _load_existing_keys  # noqa: E402


def _write_rows(path, rows):
    for r in rows:
        append_jsonl(path, r)


class TestLoadExistingKeys:
    def test_default_treats_every_row_as_done(self, tmp_path):
        path = tmp_path / "out.xlsx.jsonl"
        _write_rows(path, [
            {"instance": "i1", "method": "Plain", "seed": 0, "reason": "feasible"},
            {"instance": "i2", "method": "Plain", "seed": 0, "reason": "error"},
            {"instance": "i3", "method": "Plain", "seed": 0, "reason": "timeout"},
            {"instance": "i4", "method": "Plain", "seed": 0, "reason": "skipped_genint"},
        ])
        done = _load_existing_keys(path)
        assert done == {
            ("i1", "Plain", 0), ("i2", "Plain", 0),
            ("i3", "Plain", 0), ("i4", "Plain", 0),
        }

    def test_retry_failed_excludes_error_and_timeout_only(self, tmp_path):
        path = tmp_path / "out.xlsx.jsonl"
        _write_rows(path, [
            {"instance": "i1", "method": "Plain", "seed": 0, "reason": "feasible"},
            {"instance": "i2", "method": "Plain", "seed": 0, "reason": "error"},
            {"instance": "i3", "method": "Plain", "seed": 0, "reason": "timeout"},
            {"instance": "i4", "method": "Plain", "seed": 0, "reason": "skipped_genint"},
        ])
        done = _load_existing_keys(path, retry_failed=True)
        # i2 (error) and i3 (timeout) must be retried -> not in "done".
        # i1 (real outcome) and i4 (deterministic skip) stay done.
        assert done == {("i1", "Plain", 0), ("i4", "Plain", 0)}

    def test_missing_file_is_empty(self, tmp_path):
        assert _load_existing_keys(tmp_path / "nope.jsonl") == set()
