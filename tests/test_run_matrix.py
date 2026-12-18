"""
Tests for experiments/run_matrix.py's pure (instance,method,seed)-bookkeeping
logic. No Gurobi, no subprocess -- _load_existing_keys only ever reads a
JSONL file.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from aggregate import append_jsonl  # noqa: E402
import run_matrix  # noqa: E402
from run_matrix import _load_existing_keys, build_parser  # noqa: E402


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


class TestBuildParser:
    """build_parser() (M18) is shared by run_matrix.py's own CLI and the
    run_feasibility.py/run_optimality.py wrappers -- include_mode/
    default_tag/default_seeds let the wrappers lock down what they need
    without duplicating any argparse setup."""

    def test_default_includes_mode_and_defaults_to_optimality(self):
        args = build_parser().parse_args([])
        assert args.mode == "optimality"

    def test_include_mode_false_drops_the_flag_entirely(self):
        args = build_parser(include_mode=False).parse_args([])
        assert not hasattr(args, "mode")
        with pytest.raises(SystemExit):
            build_parser(include_mode=False).parse_args(["--mode", "feasibility"])

    def test_default_tag_and_seeds_are_overridable(self):
        args = build_parser(include_mode=False, default_tag="feasibility",
                             default_seeds=(0,)).parse_args([])
        assert args.tag == "feasibility"
        assert args.seeds == [0]
        # still overridable explicitly, same as before
        args2 = build_parser(include_mode=False, default_tag="feasibility",
                              default_seeds=(0,)).parse_args(["--seeds", "0", "1", "2"])
        assert args2.seeds == [0, 1, 2]


class TestRunBatchModeGuard:
    """run_batch() (M18) must refuse to append mode="optimality" rows into
    a JSONL that already has mode="feasibility" rows (or vice versa) --
    _load_existing_keys()/dedup_latest() have no mode dimension in their
    (instance, method, seed) key, so silently proceeding would let the two
    modes' results get treated as duplicates of each other."""

    def test_rejects_mixing_modes_in_same_jsonl(self, tmp_path, monkeypatch):
        out_path = tmp_path / "out.xlsx"
        append_jsonl(out_path.with_suffix(".xlsx.jsonl"), {
            "instance": "i1", "method": "Plain", "seed": 0,
            "mode": "feasibility", "reason": "feasible",
        })
        monkeypatch.setattr(run_matrix, "discover_instances",
                             lambda d: [Path("dummy_instance.mps")])
        args = argparse.Namespace(
            dir=Path("."), limit=None, instances=None, seeds=[0], methods=["Plain"],
            time_limit=10.0, workers=1, out=out_path, tag="x", yes=True,
            retry_failed=False, use_gseed=True,
        )
        with pytest.raises(SystemExit, match="already has rows with mode"):
            run_matrix.run_batch(args, mode="optimality")

    def test_same_mode_is_not_rejected(self, tmp_path, monkeypatch):
        out_path = tmp_path / "out.xlsx"
        append_jsonl(out_path.with_suffix(".xlsx.jsonl"), {
            "instance": "i1", "method": "Plain", "seed": 0,
            "mode": "feasibility", "reason": "feasible",
        })
        monkeypatch.setattr(run_matrix, "discover_instances",
                             lambda d: [Path("i1.mps")])
        # No jobs left to run (i1/Plain/0 already done) -- exercises the
        # "Nothing to do" early-return path, not a real feasibility_pump
        # call, while still proving the guard itself didn't fire.
        args = argparse.Namespace(
            dir=Path("."), limit=None, instances=None, seeds=[0], methods=["Plain"],
            time_limit=10.0, workers=1, out=out_path, tag="x", yes=True,
            retry_failed=False, use_gseed=True,
        )
        monkeypatch.setattr(run_matrix, "_write_config_sheet", lambda *a, **k: None)
        monkeypatch.setattr(run_matrix, "rebuild_workbook", lambda *a, **k: None)
        run_matrix.run_batch(args, mode="feasibility")  # must not raise
