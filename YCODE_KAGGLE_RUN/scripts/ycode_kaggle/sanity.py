"""The pre-flight sanity check (task spec section 6). Runs a few real training steps of one candidate configuration.

It verifies, with measurements rather than assumptions: the model loads; the dataset loads; batch tensors have the
right shapes and dtypes; the loss is finite; gradients are finite and flowing; the optimizer changes the weights;
memory and (on a GPU) utilization are recorded; a checkpoint saves, verifies and loads; training resumes from it;
validation runs. The result is a JSON-able report with a pass/fail per check and the measured speed and memory.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from ycode_kaggle import trainer
from ycode_kaggle.ckpt import CheckpointManager
from ycode_kaggle.common import Log, free_gb, read_json


def _check(report: dict, name: str, ok: bool, detail: str = "") -> bool:
    report["checks"][name] = {"ok": bool(ok), "detail": detail}
    return bool(ok)


def batch_checks(data_dir: Path, block: int, vocab: int, pad_id: int, batch: int = 2) -> tuple[bool, str]:
    import torch

    from ycode.lm.train import SFTData, check_batch

    data = SFTData(Path(data_dir), block, batch, "cpu", pad_id=pad_id, seed=0)
    gen = torch.Generator().manual_seed(0)
    x, y, m = data.batch("train", gen, ordered=True)
    ok = (x.shape == y.shape == m.shape and x.shape == (batch, block) and x.dtype == torch.long and y.dtype == torch.long
          and int(m.min()) >= 0 and int(m.sum()) > 0 and check_batch(x, y, m, vocab))
    return ok, f"x {tuple(x.shape)} {x.dtype}, mask {m.dtype} sum {int(m.sum())}, vocab {vocab}"


def changed_tensors(before: Path, after: Path) -> tuple[int, int]:
    """(tensors that differ after the steps, tensors compared), both loaded in bf16 on the CPU."""
    import torch

    from ycode.lm.train import load_checkpoint

    a, _, _ = load_checkpoint(before, "cpu", dtype=torch.bfloat16)
    b, _, _ = load_checkpoint(after, "cpu", dtype=torch.bfloat16)
    sa, sb = a.state_dict(), b.state_dict()
    diff = sum(1 for k in sa if sa[k].is_floating_point() and not torch.equal(sa[k], sb[k]))
    return diff, sum(1 for k in sa if sa[k].is_floating_point())


def run_sanity(candidate: dict, *, repo: Path, init: Path, tokenizer: Path, work: Path, small_data: Path, lr: float,
               steps: int = 12, log: Log | None = None, min_free_gb: float = 8.0) -> dict:
    """Run the checks for one candidate. Never raises for a failed check: the report says which failed."""
    log = log or Log()
    report: dict = {"candidate": candidate["id"], "checks": {}, "measured": {}, "passed": False}
    out = work / "sanity" / candidate["id"]
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    if not _check(report, "disk_space", free_gb(work) >= min_free_gb, f"{free_gb(work):.1f} GB free"):
        return report
    from ycode.lm.train import load_checkpoint

    try:
        model, tok, payload = load_checkpoint(init, "cpu")
        params, block, vocab = model.num_params(), model.cfg.block_size, model.cfg.vocab_size
        del model
        _check(report, "model_loads", True, f"{params / 1e6:.1f}M parameters, context {block}")
        ok, detail = batch_checks(small_data, block, vocab, tok.eot_id)
        _check(report, "dataset_and_batch_shapes_dtypes", ok, detail)
        if not ok:
            return report
    except Exception as exc:  # noqa: BLE001
        _check(report, "model_loads", False, repr(exc))
        return report

    cmd = trainer.train_command(candidate, data=small_data, init=init, out=out, steps=steps, lr=lr, seed=1, warmup=2,
                                save_interval=max(1, steps // 2), eval_iters=5, repo=repo)
    t0_logs = out.parent / f"{candidate['id']}_train.log"
    t0_logs.unlink(missing_ok=True)
    with trainer.GpuMonitor(interval=2.0) as mon:
        code, tail = trainer.run_streaming(cmd, t0_logs, cwd=repo, env={"PYTHONPATH": str(repo)})
    report["measured"]["gpu"] = mon.summary()
    if not _check(report, "training_runs", code == 0, "" if code == 0 else f"{trainer.classify_failure(tail)}: {tail[-400:]}"):
        return report
    rnd = trainer.read_round(out)
    rows = rnd["rows"]
    losses = [r["loss"] for r in rows]
    norms = [r["grad_norm"] for r in rows if r.get("grad_norm") is not None]
    _check(report, "loss_finite", bool(losses) and all(math.isfinite(x) for x in losses),
           f"first {losses[0]:.3f} last {losses[-1]:.3f}" if losses else "no steps logged")
    _check(report, "gradients_finite_and_flowing", bool(norms) and all(math.isfinite(n) and n > 0 for n in norms),
           f"grad norm min {min(norms):.3g} max {max(norms):.3g}" if norms else "no gradient norms logged")
    try:
        diff, total = changed_tensors(init, out)
        _check(report, "optimizer_updates_weights", diff > 0, f"{diff}/{total} tensors changed")
    except Exception as exc:  # noqa: BLE001
        _check(report, "optimizer_updates_weights", False, repr(exc))
    _check(report, "validation_runs", rnd["val_loss"] is not None and math.isfinite(rnd["val_loss"]),
           f"val loss {rnd['val_loss']}")
    tok_s = rows[-1]["tok_per_s"] if rows else None
    # seconds per step without the first steps (CUDA/FSDP start-up, kernel selection): a steady-state figure
    if len(rows) > 6:
        secs = (rows[-1]["elapsed_s"] - rows[3]["elapsed_s"]) / (len(rows) - 4)
    else:
        secs = rows[-1]["elapsed_s"] / max(1, rows[-1]["step"]) if rows else None
    report["measured"].update({"tokens_per_second": tok_s, "seconds_per_step": secs,
                               "peak_gpu_mem_mb": report["measured"]["gpu"].get("mem_peak_mb"),
                               "precision": (rnd["summary"] or {}).get("precision_plan")})
    # checkpoint save, verify, load
    mgr = CheckpointManager(work / "sanity" / f"{candidate['id']}_slots", log=log)
    try:
        mgr.save_latest(out, {"global_step": steps, "metric": None})
        _check(report, "checkpoint_saves_and_loads", mgr.usable("latest") is not None, "bf16 export verified by loading")
    except Exception as exc:  # noqa: BLE001
        _check(report, "checkpoint_saves_and_loads", False, repr(exc))
    # resume: continue the same output directory for a few more steps
    cmd2 = trainer.train_command(candidate, data=small_data, init=init, out=out, steps=steps + 4, lr=lr, seed=1, warmup=2,
                                 save_interval=None, eval_iters=0, repo=repo)
    code2, tail2 = trainer.run_streaming(cmd2, t0_logs, cwd=repo, env={"PYTHONPATH": str(repo)})
    info = read_json(out / "info.json", {}) or {}
    _check(report, "resume_continues", code2 == 0 and info.get("step") == steps + 4,
           f"after resume the checkpoint is at step {info.get('step')} (expected {steps + 4})"
           + ("" if code2 == 0 else f"; failed: {tail2[-300:]}"))
    report["passed"] = all(c["ok"] for c in report["checks"].values())
    return report
