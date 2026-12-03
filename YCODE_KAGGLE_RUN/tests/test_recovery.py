"""Recovery features: durable mirror, hourly checkpoints, 12-hour benchmark, crash-safe clock, fresh-machine resume."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest
from helpers import CPU_CANDIDATE, TOKENIZER, make_tiny_model, quick_builder, scripted_evaluator

from ycode_kaggle import orchestrator
from ycode_kaggle.ckpt import CheckpointManager
from ycode_kaggle.common import read_json, write_json

pytestmark = pytest.mark.skipif(not TOKENIZER.is_file(), reason="needs the production tokenizer (models/ycode-lm-v4)")
SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def mirror_module():
    spec = importlib.util.spec_from_file_location("durable_mirror", SCRIPTS / "durable_mirror.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_source_run(tmp_path: Path) -> Path:
    """A run root with state, logs and a verified `latest` slot."""
    src = tmp_path / "run"
    model = make_tiny_model(tmp_path / "model")
    mgr = CheckpointManager(src / "checkpoints")
    mgr.put("latest", model, {"global_step": 7, "stage": "pretrain", "bpb": 1.0})
    write_json(src / "state" / "run_state.json", {"experiment_id": "t", "global_step": 7})
    (src / "logs").mkdir(parents=True)
    (src / "logs" / "run.log").write_text("hello\n")
    return src


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def make_run(tmp_path: Path, clock: FakeClock, **cfg) -> orchestrator.Run:
    base = {"init_model": str(make_tiny_model(tmp_path / "init")), "candidates": [CPU_CANDIDATE], "skip_pretrain": True,
            "manifest_sample_rounds": 0, "min_free_gb": 1.0, "wall_clock_hours": 100.0}
    base.update(cfg)
    run = orchestrator.Run(base, tmp_path / "out", tmp_path / "work", data_builder=quick_builder(),
                           evaluator=scripted_evaluator([5, 6, 7, 8, 9]), now=clock)
    run.state["hardware"] = {"device": "cpu", "gpus": []}
    return run


# ------------------------------------------------------------------ durable mirror
def test_mirror_copies_state_and_verified_checkpoint_then_restores(tmp_path):
    dm = mirror_module()
    src = make_source_run(tmp_path)
    dst = tmp_path / "durable"
    log = dm.Log(tmp_path / "mirror.log")
    dm.tick(src, dst, 0.0, log)
    assert (dst / "files" / "state" / "run_state.json").is_file()
    m = read_json(dst / "checkpoint" / "slot_manifest.json")
    assert m["global_step"] == 7 and "optim.pt" not in m["files"]
    # a second tick with the same checkpoint does not copy it again
    dm.tick(src, dst, 0.0, log)
    assert "already on disk" in (tmp_path / "mirror.log").read_text()
    # fresh machine: the run root is gone; restore brings state and the checkpoint back as `latest`
    shutil.rmtree(src)
    dm.restore(src, dst, log)
    assert read_json(src / "state" / "run_state.json")["global_step"] == 7
    assert CheckpointManager(src / "checkpoints").usable("latest")["global_step"] == 7


def test_mirror_respects_the_free_space_floor(tmp_path):
    dm = mirror_module()
    src = make_source_run(tmp_path)
    dst = tmp_path / "durable"
    dm.tick(src, dst, 1e9, dm.Log(tmp_path / "mirror.log"))       # an impossible floor
    assert not (dst / "checkpoint").exists()
    assert "less than" in (tmp_path / "mirror.log").read_text() or "floor" in (tmp_path / "mirror.log").read_text()


def test_mirror_skips_a_corrupted_slot(tmp_path):
    dm = mirror_module()
    src = make_source_run(tmp_path)
    f = src / "checkpoints" / "latest" / "model.pt"
    data = bytearray(f.read_bytes())
    data[200] ^= 0xFF
    f.write_bytes(bytes(data))
    assert dm.newest_slot(src) is None
    dm.tick(src, tmp_path / "durable", 0.0, dm.Log(tmp_path / "mirror.log"))
    assert not (tmp_path / "durable" / "checkpoint").exists()


# -------------------------------------------------------------- orchestrator features
def test_hourly_periodic_checkpoints_follow_the_wall_clock(tmp_path):
    clock = FakeClock()
    run = make_run(tmp_path, clock, periodic_every_minutes=60, keep_periodic=5)
    run.start_clock()
    run.mgr.put("latest", Path(run.cfg["init_model"]), {"global_step": 1})
    run.maybe_periodic({"global_step": 1}, 1)
    assert run.mgr.periodic_dirs() == []                       # less than an hour
    clock.t += 3600
    run.mgr.put("latest", Path(run.cfg["init_model"]), {"global_step": 2})
    run.maybe_periodic({"global_step": 2}, 2)
    clock.t += 1800
    run.maybe_periodic({"global_step": 3}, 3)                  # only 30 minutes after the last one
    assert [p.name for p in run.mgr.periodic_dirs()] == ["step_2"]


def test_benchmark_runs_every_12_hours_and_compares_with_baseline(tmp_path):
    clock = FakeClock()
    run = make_run(tmp_path, clock, benchmark_every_hours=12)
    run.start_clock()
    write_json(run.root / "evaluation" / "baseline_results.json", scripted_evaluator([3])(
        Path("x"), tmp_path / "b", device="cpu", data_val=None, log=print))
    run.mgr.put("latest", Path(run.cfg["init_model"]), {"global_step": 1})
    run.maybe_benchmark()
    assert not run.state.get("benchmarks")                      # not yet 12 hours
    clock.t += 12 * 3600
    run.maybe_benchmark()
    assert len(run.state["benchmarks"]) == 1
    assert (run.root / "evaluation" / "benchmark_01" / "comparison.json").is_file()
    run.maybe_benchmark()
    assert len(run.state["benchmarks"]) == 1                    # the next one is due 12 hours later


def test_elapsed_time_survives_a_crash(tmp_path):
    clock = FakeClock()
    run = make_run(tmp_path, clock)
    run.start_clock()
    clock.t += 5000
    run.save()                                                  # any save; no clean exit follows ("crash")
    run2 = make_run(tmp_path, clock)
    assert run2.state["elapsed_seconds_prior"] == pytest.approx(5000)
    run2.start_clock()
    clock.t += 100
    assert run2.elapsed_total() == pytest.approx(5100)


def test_fresh_machine_rebuilds_scratch_inputs(tmp_path):
    clock = FakeClock()
    run = make_run(tmp_path, clock)
    run.start_clock()
    run.phase_environment()
    run.phase_data()
    assert (run.work / "data_val" / "sft_index.npy").is_file()
    shutil.rmtree(run.work)                                     # a new container: the scratch directory is empty
    run2 = make_run(tmp_path, clock)
    run2.state["hardware"] = {"device": "cpu", "gpus": []}
    run2.start_clock()
    run2.ensure_work_inputs()
    assert (run2.work / "data_val" / "sft_index.npy").is_file()
