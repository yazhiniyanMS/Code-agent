"""Human-readable reports for the two moments a person needs one: the sanity check (pass or fail) and a stopped run.

Every number is labelled MEASURED (it came from a step the run actually executed) or ESTIMATE (a projection or a planner
figure). A failed sanity check produces a report that says which check failed, the evidence, the tail of the trainer log, and
the most likely causes and next actions: the notebook shows it and stops; it never goes on to a long run.
"""

from __future__ import annotations

import time
from pathlib import Path

from ycode_kaggle.common import read_json, scrub

ADVICE = {
    "disk_space": "Not enough scratch disk for a round. Free space, or train fewer layers / the v4 fallback (`--skip-pretrain` also saves disk).",
    "model_loads": "The model directory is not a readable YCode checkpoint. Check that all 104 files of ycode-lm-v5 were uploaded to the model dataset root (model.pt + 103 shards), and the dataset is attached.",
    "dataset_and_batch_shapes_dtypes": "The data builder produced malformed batches. This is a code problem, not a hardware one: send logs/sanity_*_train.log and this report.",
    "training_runs": "The trainer exited with an error. If the detail says `oom`, the candidate does not fit this GPU: the run moves to the next smaller candidate automatically; if every candidate failed, the GPU is too small for v5 (use a bigger accelerator or the v4 fallback). If it says `error`, read the log tail below.",
    "loss_finite": "Loss was NaN/Inf in the first steps: for fp16 this is usually an overflow. The next candidate is tried; if all fail, report the log.",
    "gradients_finite_and_flowing": "Gradient norms were zero or non-finite, so nothing would be learned. Do not train; send the log.",
    "optimizer_updates_weights": "No weight changed after the steps, so training is a no-op. Do not train; send the log.",
    "validation_runs": "The validation pass did not return a finite loss.",
    "checkpoint_saves_and_loads": "A checkpoint was written but did not verify by loading. This blocks training: a run that cannot be saved cannot be resumed. Check disk space and the log.",
    "resume_continues": "Training did not resume from its checkpoint at the right step: a disconnected session could not be continued. Do not start a long run.",
}


def sanity_markdown(reports: list[dict], env: dict | None, *, budget_hours: float | None = None) -> str:
    """The sanity report. ``reports`` is the list in logs/sanity_report.json (one entry per candidate tried)."""
    L: list[str] = []
    passed = [r for r in reports if r.get("passed")]
    L.append("# Sanity check: " + ("PASSED" if passed else "FAILED") + "\n")
    if env:
        gpus = ", ".join(f"{g['name']} ({g['memory_gb']} GB, capability {g['capability']}, native bf16: {g['bf16']})"
                         for g in env.get("gpus", [])) or "none"
        L.append(f"Hardware (MEASURED): {gpus}; torch {env.get('torch')}, CUDA {env.get('cuda_version')}, RAM "
                 f"{env.get('ram_total_gb')} GB, Python {env.get('python')}.\n")
    if not reports:
        L.append("**No candidate configuration could be tried.** Likely causes: no GPU was found, or the model for every "
                 "candidate was missing (the v4 fallback needs the optional `ycode-lm-v4` dataset). Check the diagnostics in cell 1.\n")
    for r in reports:
        L.append(f"## Candidate `{r['candidate']}`: {'PASSED' if r.get('passed') else 'FAILED'}\n")
        L.append("| check | result | evidence (MEASURED) |\n| --- | --- | --- |")
        for name, c in r["checks"].items():
            L.append(f"| {name} | {'ok' if c['ok'] else '**FAIL**'} | {scrub(str(c['detail']))[:300].replace('|', '/')} |")
        m = r.get("measured", {})
        L.append("")
        L.append(f"MEASURED: {m.get('tokens_per_second')} tokens/s, {m.get('seconds_per_step')} s/step (steady state), "
                 f"peak GPU memory {m.get('peak_gpu_mem_mb')} MB, mean GPU utilization "
                 f"{(m.get('gpu') or {}).get('util_mean')}% over {(m.get('gpu') or {}).get('samples')} samples.\n")
        failed = [k for k, c in r["checks"].items() if not c["ok"]]
        for k in failed:
            L.append(f"- **{k}**: {ADVICE.get(k, 'see the log')}")
        if failed:
            L.append("")
    if passed:
        r = passed[0]
        m = r["measured"]
        L.append("## Projection (ESTIMATE, extrapolated from the few steps above)\n")
        sps, tps = m.get("seconds_per_step"), m.get("tokens_per_second")
        if sps and tps:
            hours = budget_hours or 8.0
            L.append(f"- Steady speed measured over a handful of steps: {tps:.0f} tokens/s. At that speed `{hours:g}` hours would "
                     f"process about {tps * hours * 3600 / 1e6:.0f}M tokens **if** nothing else took time. Checkpoint saves, "
                     "evaluation and data preparation will take a real share (typically 15-30% for a 1.5B model: unmeasured). "
                     "Treat this as an upper bound.")
        L.append(f"- Chosen configuration: `{r['candidate']}`. Planner memory estimate vs measured peak: see the table above "
                 "(estimate was only used to order candidates).")
        L.append("\n**Next step:** set `MODE = \"full\"` in the notebook and run it again. It repeats this short check first "
                 "(a fresh Kaggle session does not keep this one) and stops by itself if it fails.")
    else:
        L.append("## Do not start the full run\n")
        L.append("No candidate passed. The advice per failed check is above; the trainer logs are in `logs/` "
                 "(`sanity/` folder of the work directory is copied to `logs/sanity_logs/`).")
    return "\n".join(L) + "\n"


def failure_markdown(state: dict, reason: str, root: Path, exc_text: str | None = None) -> str:
    """Why a run stopped: last events, the failing round's log tail, free-space and checkpoint facts."""
    L = ["# Run stopped\n", f"**Reason:** {scrub(reason)}\n"]
    if exc_text:
        L += ["```", scrub(exc_text)[-1800:], "```\n"]
    L.append(f"Experiment `{state.get('experiment_id')}`; phases done: {', '.join(sorted(state.get('phases', {}))) or 'none'}; "
             f"rounds {state.get('rounds_done')}, pretraining rounds {state.get('pre_rounds_done')}, steps {state.get('global_step')}.\n")
    ev = state.get("events", [])[-8:]
    if ev:
        L.append("Last events: " + "; ".join(f"{e['kind']}" + (f" ({e.get('status')})" if e.get('status') else "") for e in ev) + "\n")
    logs = sorted((root / "logs").glob("*_round_*_train.log"), key=lambda p: p.stat().st_mtime)
    if logs:
        tail = logs[-1].read_text()[-1500:]
        L += [f"Tail of `{logs[-1].name}` (the most recent trainer log):", "```", scrub(tail), "```\n"]
    L.append("The last verified checkpoint (if any) is untouched in `checkpoints/`. To continue, fix the cause and run the "
             "notebook again with the same output restored (see the guide: 'If Kaggle disconnects').")
    return "\n".join(L) + "\n"


def write_sanity_report(root: Path, env: dict | None, reports: list[dict], budget_hours: float | None = None) -> Path:
    path = root / "reports" / "sanity_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sanity_markdown(reports, env, budget_hours=budget_hours))
    return path


def write_failure_report(root: Path, state: dict, reason: str, exc_text: str | None = None) -> Path:
    path = root / "reports" / "run_stopped.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(failure_markdown(state, reason, root, exc_text))
    return path
