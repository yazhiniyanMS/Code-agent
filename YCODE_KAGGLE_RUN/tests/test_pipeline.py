"""End-to-end tests of the harness on CPU with a tiny random model (no GPU needed)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from helpers import CPU_CANDIDATE, TOKENIZER, corpus_fixture, make_tiny_model, quick_builder, scripted_evaluator

from ycode_kaggle import ckpt, orchestrator
from ycode_kaggle.common import read_json

pytestmark = pytest.mark.skipif(not TOKENIZER.is_file(), reason="needs the production tokenizer.json")


def make_run(tmp_path, metrics, **cfg):
    model = make_tiny_model(tmp_path / "model")
    base = {"init_model": str(model), "candidates": [CPU_CANDIDATE], "steps_per_round": 6, "skip_pilots": True,
            "skip_pretrain": True, "manifest_sample_rounds": 0, "min_free_gb": 1.0,
            "eval_every_rounds": 1, "periodic_every_rounds": 2, "patience": 2, "sanity_steps": 4,
            "wall_clock_hours": 1.0, "reserve_minutes": 1, "baseline_limit": 2}
    base.update(cfg)
    calls: list = []
    bpb = base.pop("fake_bpb", 1.5)
    run = orchestrator.Run(base, tmp_path / "out", tmp_path / "work", data_builder=quick_builder(),
                           evaluator=scripted_evaluator(metrics, calls, bpb=bpb))
    return run, calls


def test_full_run_sanity_slots_and_early_stop(tmp_path):
    run, calls = make_run(tmp_path, [5, 5, 7, 7, 7, 7, 7, 7, 7, 7])  # baseline 5, then 5 (no gain), 7 (gain), 7, 7 -> stop
    state = run.execute()
    assert state["stopped"] is None, state["stopped"]
    for phase in ("environment", "data", "baseline", "sanity", "pilots", "main", "final"):
        assert phase in state["phases"], phase
    sanity_report = read_json(run.root / "logs" / "sanity_report.json")
    checks = sanity_report[0]["checks"]
    assert sanity_report[0]["passed"], {k: v for k, v in checks.items() if not v["ok"]}
    assert {"model_loads", "dataset_and_batch_shapes_dtypes", "loss_finite", "gradients_finite_and_flowing",
            "optimizer_updates_weights", "validation_runs", "checkpoint_saves_and_loads", "resume_continues"} <= set(checks)
    # slots exist, verify by loading, and best is the better evaluated round
    mgr = run.mgr
    assert mgr.usable("latest") and mgr.usable("best")
    assert (run.root / "checkpoints" / "baseline" / "baseline_pointer.json").is_file()
    assert state["best_metric"] == 7
    assert state["rounds_done"] >= 4
    # early stopping, not the clock, ended the run
    assert any(e["kind"] == "early_stop" for e in state["events"])
    # logs
    assert (run.root / "logs" / "training_log.csv").read_text().count("\n") > 10
    assert (run.root / "evaluation" / "comparison.json").is_file()
    cmp = read_json(run.root / "evaluation" / "comparison.json")
    assert cmp["selection_metric"]["baseline"] == 5


def test_restart_skips_finished_phases_and_continues(tmp_path):
    run, _ = make_run(tmp_path, [5, 6, 7, 8, 9, 10, 11, 12], patience=50, wall_clock_hours=1.0)
    run.cfg["max_rounds_for_test"] = 2
    # stop the main loop after two rounds by shrinking the wall clock budget via a fake clock
    ticks = {"t": 0.0}
    run.now = lambda: ticks["t"]
    run.start_clock()
    run.phase_environment(); run.phase_data(); run.phase_baseline(); run.phase_sanity(); run.phase_pilots()
    out = run.train_rounds(label="main", n_rounds=2, arm="production", lr=2e-5, start_round=1, promote=True,
                           evaluate_every=1)
    run.mark("pilots_done_test")
    assert run.state["rounds_done"] == 2
    step_after = run.state["global_step"]
    # "a new container": same output dir, work dir wiped (the live training dir is gone), state kept
    shutil.rmtree(tmp_path / "work" / "cur")
    run2 = orchestrator.Run({**run.cfg}, tmp_path / "out", tmp_path / "work", data_builder=quick_builder(),
                            evaluator=scripted_evaluator([9, 9, 9]))
    assert run2.state["rounds_done"] == 2 and run2.state["global_step"] == step_after
    src, _ = run2.current_weights()
    assert src.name in ("latest", "best") or src.parent.name == "periodic", src
    run2.start_clock()
    run2.train_rounds(label="main", n_rounds=1, arm="production", lr=2e-5, start_round=3, promote=True)
    assert run2.state["rounds_done"] == 3
    assert run2.mgr.usable("latest")["global_step"] == run2.state["global_step"]


def test_nonfinite_loss_stops_round_and_keeps_verified_checkpoint(tmp_path, monkeypatch):
    run, _ = make_run(tmp_path, [5, 6, 7], max_retries_per_round=1)
    run.start_clock()
    run.phase_environment(); run.phase_data(); run.phase_baseline(); run.phase_sanity(); run.phase_pilots()
    run.train_rounds(label="main", n_rounds=1, arm="production", lr=2e-5, start_round=1, promote=True)
    good = run.mgr.usable("latest")
    good_hash = good["files"]["model.pt"]
    # a learning rate that produces non-finite weights: the round must fail, the slot must be untouched, retries are bounded
    with pytest.raises(orchestrator.Stop):
        run.train_rounds(label="main", n_rounds=1, arm="production", lr=float("nan"), start_round=2, promote=True)
    assert run.mgr.usable("latest")["files"]["model.pt"] == good_hash
    kinds = [e["kind"] for e in run.state["events"]]
    assert "round_failed" in kinds


def test_corrupted_latest_is_detected_and_not_used(tmp_path):
    run, _ = make_run(tmp_path, [5, 6, 7])
    run.start_clock()
    run.phase_environment(); run.phase_data(); run.phase_baseline(); run.phase_sanity(); run.phase_pilots()
    run.train_rounds(label="main", n_rounds=2, arm="production", lr=2e-5, start_round=1, promote=True, evaluate_every=1)
    assert run.mgr.usable("best")
    shard = next((run.mgr.slot("latest")).glob("model-*.pt"), None) or run.mgr.slot("latest") / "model.pt"
    with shard.open("r+b") as f:  # flip a byte
        f.seek(100)
        b = f.read(1)
        f.seek(100)
        f.write(bytes([b[0] ^ 0xFF]))
    assert run.mgr.usable("latest") is None
    name, path = run.mgr.restorable()
    assert name == "best"


def test_slot_replacement_is_atomic_and_old_slot_survives_failure(tmp_path, monkeypatch):
    model = make_tiny_model(tmp_path / "m")
    mgr = ckpt.CheckpointManager(tmp_path / "slots")
    mgr.put("latest", model, {"global_step": 1})
    first = mgr.usable("latest")["files"]["model.pt"]
    # a second save that fails verification must leave the first slot in place
    real = ckpt.verify_slot

    def boom(slot, **kw):
        if str(slot).endswith(".staging"):
            raise ckpt.CheckpointError("simulated corrupt staging")
        return real(slot, **kw)

    monkeypatch.setattr(ckpt, "verify_slot", boom)
    with pytest.raises(ckpt.CheckpointError):
        mgr.put("latest", model, {"global_step": 2})
    monkeypatch.setattr(ckpt, "verify_slot", real)
    assert mgr.usable("latest")["files"]["model.pt"] == first
    assert not (tmp_path / "slots" / "latest.staging").exists()


def test_periodic_pruning_only_after_new_one_verified(tmp_path):
    model = make_tiny_model(tmp_path / "m")
    mgr = ckpt.CheckpointManager(tmp_path / "slots", keep_periodic=2)
    mgr.put("latest", model, {"global_step": 1})
    for s in (10, 20, 30):
        mgr.save_periodic({"global_step": s})
    assert [p.name for p in mgr.periodic_dirs()] == ["step_20", "step_30"]


def test_wall_clock_stops_before_budget(tmp_path):
    run, _ = make_run(tmp_path, [5, 6, 7, 8], wall_clock_hours=0.0001, reserve_minutes=0.001)
    state = run.execute()
    assert state["phases"].get("main")
    assert state["rounds_done"] == 0
    assert any(e["kind"] == "wall_clock_stop" for e in state["events"])


def pretrain_run(tmp_path, fake_baseline_bpb):
    run, _ = make_run(tmp_path, [5, 6, 7, 8], skip_pretrain=False, corpus_builder=corpus_fixture(tmp_path),
                      pretrain_steps_per_round=6, pretrain_max_rounds=2, pretrain_patience=5, pretrain_max_mb=1,
                      bpb_max_chars=6000, fake_bpb=fake_baseline_bpb, pretrain_pilot=False)
    run.start_clock()
    for phase in (run.phase_environment, run.phase_data, run.phase_corpus, run.phase_baseline, run.phase_sanity,
                  run.phase_pretrain, run.phase_pilots):
        phase()
    return run


def test_pretraining_stage_builds_licensed_corpus_and_hands_best_checkpoint_to_sft(tmp_path):
    run = pretrain_run(tmp_path, fake_baseline_bpb=99.0)         # any real bpb beats this, so pretraining "helped"
    st = run.state
    manifest = read_json(run.root / "dataset" / "pretrain_manifest.json")
    assert manifest["holdout_packages"] == ["holdpkg"] and manifest["packages"]["permissive"] == 1
    audit = read_json(run.root / "dataset" / "license_audit.json")
    assert audit["stdlib_license"] == "PSF-2.0" and audit["policy"]["excluded"] == ["copyleft", "unknown"]
    assert st["pre_rounds_done"] == 2 and st["best_bpb"] is not None
    assert run.mgr.usable("pretrain_best")
    assert st["phases"]["pretrain"]["used_for_sft"] is True
    assert st["sft_init"] == str(run.mgr.slot("pretrain_best"))
    assert not (tmp_path / "work" / "cur_pre").exists()
    # instruction tuning starts from the pretrained checkpoint, not from the original model
    run.train_rounds(label="main", n_rounds=1, arm="production", lr=2e-5, start_round=1, promote=True)
    log = (run.root / "logs" / "sft_round_001_train.log").read_text()
    assert str(run.mgr.slot("pretrain_best")) in log.split("Loaded", 1)[1].split("\n")[0]
    assert run.mgr.usable("latest")["stage"] == "sft"


def test_pretraining_that_does_not_beat_baseline_is_not_used(tmp_path):
    run = pretrain_run(tmp_path, fake_baseline_bpb=0.01)         # nothing beats this
    assert run.state["phases"]["pretrain"]["used_for_sft"] is False
    assert run.state["sft_init"] is None and run.sft_init() == Path(run.state["init_model"])


def test_pretraining_is_skipped_cleanly_without_a_corpus(tmp_path):
    run, _ = make_run(tmp_path, [5, 6])
    state = run.execute()
    assert state["phases"]["pretrain"].get("skipped") is True
