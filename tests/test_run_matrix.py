"""
Tests for experiments/run_matrix.py's pure (instance,method,seed)-bookkeeping
logic. No Gurobi, no subprocess -- _load_existing_keys only ever reads a
JSONL file.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from aggregate import append_jsonl  # noqa: E402
import run_matrix  # noqa: E402
import _run_matrix_worker as worker  # noqa: E402
from run_matrix import _load_existing_keys, _killed_row, build_parser, run_one  # noqa: E402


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


class TestMakeCheckpointWriter:
    """_run_matrix_worker._make_checkpoint_writer (M19): throttled, atomic
    checkpoint_fn builder passed to feasibility_pump()."""

    def test_none_path_returns_none(self):
        assert worker._make_checkpoint_writer(None) is None

    def test_first_call_always_writes_regardless_of_monotonic_origin(self, tmp_path, monkeypatch):
        # time.monotonic()'s reference point is arbitrary (often a large
        # boot-relative value, not 0) -- the very first checkpoint call must
        # still write, not be wrongly throttled against a literal 0.0 origin.
        monkeypatch.setattr(worker.time, "monotonic", lambda: 123456.0)
        path = tmp_path / "cp.json"
        write = worker._make_checkpoint_writer(str(path))
        write({"iterations": 1})
        assert json.loads(path.read_text()) == {"iterations": 1}

    def test_throttles_rapid_successive_writes(self, tmp_path, monkeypatch):
        path = tmp_path / "cp.json"
        clock = {"t": 0.0}
        monkeypatch.setattr(worker.time, "monotonic", lambda: clock["t"])
        write = worker._make_checkpoint_writer(str(path))

        write({"iterations": 1})
        assert json.loads(path.read_text())["iterations"] == 1

        clock["t"] = 0.5  # within the 2s throttle window
        write({"iterations": 2})
        assert json.loads(path.read_text())["iterations"] == 1  # still the old value

        clock["t"] = 5.0  # past the throttle window
        write({"iterations": 3})
        assert json.loads(path.read_text())["iterations"] == 3

    def test_no_leftover_tmp_file_after_a_write(self, tmp_path):
        path = tmp_path / "cp.json"
        write = worker._make_checkpoint_writer(str(path))
        write({"iterations": 1})
        assert not path.with_suffix(path.suffix + ".tmp").exists()


class TestRunJobCheckpointCleanup:
    """_run_matrix_worker.run_job (M19): a stale checkpoint from a previous
    killed attempt at the same path must never be mistaken for the current
    attempt's progress, and a normal completion must leave no checkpoint
    file behind."""

    def test_stale_checkpoint_deleted_at_job_start(self, tmp_path):
        from structural_fp.io import make_covering_milp
        import gurobipy as gp

        model = make_covering_milp(n=6)
        inst_path = tmp_path / "inst.mps"
        model.write(str(inst_path))

        cp_path = tmp_path / "cp.json"
        cp_path.write_text(json.dumps({"iterations": 999}))  # stale leftover

        worker.run_job(str(inst_path), "Plain", 0, 30.0, False, mode="feasibility",
                        checkpoint_path=str(cp_path))
        # Normal completion -- stale leftover gone, and no new one left behind.
        assert not cp_path.exists()


class TestKilledRowRecovery:
    """run_matrix._killed_row (M19): recovers real partial stats from a
    checkpoint on timeout/error, and never fabricates 0 for a field that's
    genuinely unknown (distinguishing "really zero" from "lost/unrecorded")."""

    def test_no_checkpoint_file_all_stat_fields_are_none(self, tmp_path):
        row = _killed_row("timeout", "optimality", "Plain", tmp_path / "missing.json")
        assert row["partial"] is False
        assert row["reason"] == "timeout"
        for field in ("iterations", "cuts_added", "time_sec", "perturbations"):
            assert row[field] is None
        assert row["time_sec"] is None  # never fabricated as 0.0 or time_limit

    def test_valid_checkpoint_recovers_real_stats_and_sets_partial(self, tmp_path):
        cp_path = tmp_path / "cp.json"
        cp_path.write_text(json.dumps({
            "iterations": 7, "cuts_added": 42, "perturbations": 2,
            "cuts_by_type": {"VertexCut": 42}, "time_sec": 123.45,
            "time_pump_sec": 10.0, "time_face_probe_sec": 90.0,
            "time_structure_detect_sec": 20.0, "time_cut_insert_sec": 3.45,
            "time_bound_sec": 0.0, "face_probe_cuts": 1, "probe_vertex_cuts": 0,
            "fallback_cuts": 0, "best_obj": None, "bound": None,
            "n_feasible_found": 0, "n_incumbent_updates": 0,
        }))
        row = _killed_row("timeout", "optimality", "Plain", cp_path)
        assert row["partial"] is True
        assert row["iterations"] == 7
        assert row["cuts_added"] == 42
        assert row["time_sec"] == 123.45
        assert row["cuts_by_type"] == {"VertexCut": 42}
        # Read-and-recover is one-shot: the checkpoint is consumed (never
        # left around to be misread as belonging to a later attempt).
        assert not cp_path.exists()

    def test_corrupt_checkpoint_falls_back_to_none_not_misread(self, tmp_path):
        cp_path = tmp_path / "cp.json"
        cp_path.write_text("{not valid json")  # e.g. killed mid-write
        row = _killed_row("timeout", "optimality", "Plain", cp_path)
        assert row["partial"] is False
        assert row["iterations"] is None
        assert not cp_path.exists()  # still cleaned up

    def test_error_note_only_attached_for_error_reason(self, tmp_path):
        row = _killed_row("error", "optimality", "Plain", tmp_path / "missing.json",
                           error_note="boom")
        assert row["error_note"] == "boom"
        row2 = _killed_row("timeout", "optimality", "Plain", tmp_path / "missing.json")
        assert "error_note" not in row2


class TestRunOneWallClock:
    """run_one (M19): a parent-measured time_wall_sec must always be
    populated, on every path (success/timeout/error), and must never be
    confused with FP-internal time_sec."""

    def test_timeout_path_has_positive_wall_time(self, monkeypatch):
        def fake_run(*args, **kwargs):
            raise subprocess.TimeoutExpired(cmd="x", timeout=kwargs.get("timeout", 1))
        monkeypatch.setattr(run_matrix.subprocess, "run", fake_run)
        row = run_one(Path("dummy.mps"), "Plain", 0, 10.0, False, "optimality")
        assert row["reason"] == "timeout"
        assert row["time_wall_sec"] is not None
        assert row["time_wall_sec"] >= 0.0

    def test_error_path_has_wall_time(self, monkeypatch):
        class FakeProc:
            returncode = 1
            stdout = ""
            stderr = "boom\n"
        monkeypatch.setattr(run_matrix.subprocess, "run", lambda *a, **k: FakeProc())
        row = run_one(Path("dummy.mps"), "Plain", 0, 10.0, False, "optimality")
        assert row["reason"] == "error"
        assert row["time_wall_sec"] is not None

    def test_success_path_has_wall_time_and_passes_through_stdout(self, monkeypatch):
        class FakeProc:
            returncode = 0
            stdout = json.dumps({"reason": "feasible", "time_sec": 3.3}) + "\n"
            stderr = ""
        monkeypatch.setattr(run_matrix.subprocess, "run", lambda *a, **k: FakeProc())
        row = run_one(Path("dummy.mps"), "Plain", 0, 10.0, False, "optimality")
        assert row["reason"] == "feasible"
        assert row["time_sec"] == 3.3
        assert row["time_wall_sec"] is not None
        assert row["partial"] is False


class TestBuildParserTimeLimitAndGrace:
    def test_default_time_limit_is_overridable_per_wrapper(self):
        args = build_parser(include_mode=False, default_time_limit=1800.0).parse_args([])
        assert args.time_limit == 1800.0

    def test_time_limit_still_explicitly_overridable(self):
        args = build_parser(include_mode=False, default_time_limit=1800.0).parse_args(
            ["--time-limit", "45"])
        assert args.time_limit == 45.0

    def test_subprocess_grace_sec_defaults_to_60_and_is_overridable(self):
        args = build_parser().parse_args([])
        assert args.subprocess_grace_sec == 60.0
        args2 = build_parser().parse_args(["--subprocess-grace-sec", "120"])
        assert args2.subprocess_grace_sec == 120.0


class TestKilledRowFeasibleConsistency:
    """Post-ship review item 5: a recovered optimality-mode checkpoint with
    a real best_obj must not also report feasible=False -- that would
    contradict the checkpoint's own recovered best_obj. Feasibility mode
    never has this inconsistency (it returns immediately on confirming a
    feasible point, so a row that needed recovery can never have found one)."""

    def test_optimality_recovers_feasible_true_when_best_obj_present(self, tmp_path):
        cp_path = tmp_path / "cp.json"
        cp_path.write_text(json.dumps({
            "iterations": 4, "cuts_added": 1, "cuts_by_type": {"VertexCut": 1},
            "best_obj": 7.0, "bound": 3.0, "n_feasible_found": 2,
            "n_incumbent_updates": 1,
        }))
        row = _killed_row("timeout", "optimality", "Plain", cp_path)
        assert row["best_obj"] == 7.0
        assert row["feasible"] is True

    def test_optimality_stays_infeasible_when_no_incumbent_recovered(self, tmp_path):
        cp_path = tmp_path / "cp.json"
        cp_path.write_text(json.dumps({"iterations": 1, "best_obj": None}))
        row = _killed_row("timeout", "optimality", "Plain", cp_path)
        assert row["feasible"] is False

    def test_feasibility_mode_always_stays_infeasible_regardless_of_checkpoint(self, tmp_path):
        cp_path = tmp_path / "cp.json"
        cp_path.write_text(json.dumps({"iterations": 4, "cuts_added": 2}))
        row = _killed_row("timeout", "feasibility", "Plain", cp_path)
        assert row["feasible"] is False


class TestRunOneStaleCheckpointAndMalformedStdout:
    """Post-ship review item 5: two more external-timeout/checkpoint edge
    cases worth hardening against."""

    def test_stale_checkpoint_deleted_before_subprocess_launch(self, tmp_path, monkeypatch):
        cp_path = tmp_path / "cp.json"
        cp_path.write_text(json.dumps({"iterations": 999}))  # stale leftover

        captured = {}
        def fake_run(cmd, **kwargs):
            # The stale file must already be gone by the time the
            # subprocess would be launched -- otherwise a worker that dies
            # before reaching its own startup cleanup would leave this
            # old attempt's data to be misread as the new attempt's.
            captured["existed_at_launch"] = cp_path.exists()
            raise subprocess.TimeoutExpired(cmd="x", timeout=kwargs.get("timeout", 1))
        monkeypatch.setattr(run_matrix.subprocess, "run", fake_run)

        run_one(Path("dummy.mps"), "Plain", 0, 10.0, False, "optimality", cp_path)
        assert captured["existed_at_launch"] is False

    def test_malformed_stdout_does_not_crash_and_reports_error(self, monkeypatch):
        class FakeProc:
            returncode = 0
            stdout = "not valid json\n"
            stderr = ""
        monkeypatch.setattr(run_matrix.subprocess, "run", lambda *a, **k: FakeProc())
        row = run_one(Path("dummy.mps"), "Plain", 0, 10.0, False, "optimality")
        assert row["reason"] == "error"
        assert row["time_wall_sec"] is not None
        assert "error_note" in row
