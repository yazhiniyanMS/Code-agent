"""Hardware detection and the ordered list of training configurations to try.

The planner is a pure function of the detected hardware, so it is unit-tested without a GPU. It proposes
candidate configurations best-first; the sanity phase runs a few real steps of each candidate until one works
(finite loss, no out-of-memory) and records the measured memory and speed. The estimates here only order the
candidates and rule out the hopeless ones: they are not claims about speed.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys

V5_PARAMS = 1_523_202_304
V4_PARAMS = 100_047_616
V5 = {"name": "ycode-lm-v5", "params": V5_PARAMS, "n_layer": 34, "n_embd": 2048, "block": 1024}
V4 = {"name": "ycode-lm-v4", "params": V4_PARAMS, "n_layer": 34, "n_embd": 512, "block": 1024}


def environment_report() -> dict:
    """GPU name and memory, CUDA, torch, RAM, disk, python: printed at startup and stored with the run."""
    import torch

    rep = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
           "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda,
           "cpu_count": os.cpu_count(), "gpus": []}
    try:
        with open("/proc/meminfo") as f:
            mem = {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in f if ":" in line)}
        rep["ram_total_gb"] = round(int(mem["MemTotal"].split()[0]) / 1e6, 1)
        rep["ram_available_gb"] = round(int(mem["MemAvailable"].split()[0]) / 1e6, 1)
    except (OSError, KeyError, ValueError):
        pass
    for path in ("/kaggle/working", "/kaggle/temp", "/tmp", "."):
        if os.path.isdir(path):
            rep.setdefault("disk_free_gb", {})[path] = round(shutil.disk_usage(path).free / 1e9, 1)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            rep["gpus"].append({"index": i, "name": p.name, "memory_gb": round(p.total_memory / 1e9, 1),
                                "capability": f"{p.major}.{p.minor}",
                                # native bf16 units only (Ampere or newer), the repository's own test; torch's
                                # is_bf16_supported() also counts slow emulation (a T4 would report True)
                                "bf16": p.major >= 8, "bf16_emulated_only": p.major < 8
                                and bool(torch.cuda.is_bf16_supported())})
    rep["device"] = "cuda" if rep["gpus"] else "cpu"
    rep["nvidia_smi"] = _nvidia_smi_line()
    return rep


def _nvidia_smi_line() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        return out.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def estimate_train_gb(model: dict, *, trained_fraction: float, optimizer: str, batch: int, shard_ways: int = 1,
                      grad_checkpoint: bool = True) -> float:
    """Rough GPU memory per device: fp32 master weights, gradients and optimizer state of the trained part,
    plus activations. AdamW keeps two fp32 states, Lion one bf16 state, Muon one fp32 state."""
    p = model["params"]
    state_bytes = {"adamw": 8, "muon": 4, "lion": 2}[optimizer]
    trained = p * trained_fraction
    weights = p * 4 / shard_ways
    grads = trained * (0 if optimizer == "lion" else 4) / shard_ways       # Lion updates during backward
    states = trained * state_bytes / shard_ways
    unit = batch * model["block"] * model["n_embd"] * 2          # one activation tensor, 16-bit
    # without checkpointing every layer keeps ~34 such tensors; with it, one input per layer plus one layer recomputed
    acts = unit * ((model["n_layer"] + 34) if grad_checkpoint else 34 * model["n_layer"])
    acts += batch * model["block"] * 8192 * 4 * 3                              # logits (vocab 8192) in fp32
    return (weights + grads + states + acts) / 1e9


def candidates(hw: dict) -> list[dict]:
    """Ordered configurations to try, best first, each with the reasons and the risks."""
    gpus = hw.get("gpus") or []
    out: list[dict] = []
    if not gpus:
        return [{"id": "cpu-v4", "model": V4, "device": "cpu", "precision": "fp32", "optimizer": "adamw", "nproc": 0,
                 "shard": False, "train_layers": None, "batch_size": 4, "grad_accum": 1, "grad_checkpoint": False,
                 "est_gb": None, "why": "no GPU: only the 100M model, as a functional smoke test",
                 "risks": ["not a real training run"]}]
    n = len(gpus)
    mem = min(g["memory_gb"] for g in gpus)
    bf16 = bool(gpus[0].get("bf16"))
    prec = "bf16" if bf16 else "fp16"

    def add(cid, model, optimizer, *, shard=False, ways=1, nproc=1, layers=None, batch=4, accum=4, ckpt=True, why="", risks=()):
        frac = 1.0 if layers is None else layers / model["n_layer"]
        est = estimate_train_gb(model, trained_fraction=frac, optimizer=optimizer, batch=batch, shard_ways=ways,
                                grad_checkpoint=ckpt)
        if est <= mem * 0.92:
            out.append({"id": cid, "model": model, "device": "cuda", "precision": prec, "optimizer": optimizer,
                        "nproc": nproc, "shard": shard, "train_layers": layers, "batch_size": batch,
                        "grad_accum": accum, "grad_checkpoint": ckpt, "est_gb": round(est, 1), "why": why,
                        "risks": list(risks)})

    if mem >= 40:
        add("v5-adamw-single", V5, "adamw", batch=8, accum=2, ckpt=False,
            why="a large bf16-capable GPU holds the full-precision weights, gradients and both AdamW states",
            risks=["untested here: no GPU in the authoring environment"])
    if bf16:
        add("v5-lion-single", V5, "lion", batch=8, accum=2,
            why="Lion updates during backward and keeps one bf16 state per weight: full fine-tuning in ~10 GB; "
                "the recipe of the CPU runs (fine-tuned v4: dev 3->37)",
            risks=["Lion needs grad_accum 1 in the trainer: accum is folded into the batch", "untested on a GPU"])
    if not bf16 and n >= 2:
        add("v5-muon-fsdp", V5, "muon", shard=True, ways=n, nproc=n, batch=4, accum=4,
            why="no bf16 units (T4/P100 class): fp16 with dynamic loss scaling; FSDP shards weights, gradients and "
                "optimizer state over the GPUs; Muon keeps one state (the repository's own plan for 2xT4)",
            risks=["fp16 overflow skips steps (counted in the log)", "FSDP + Muon path never ran on a GPU in this "
                   "repository's recorded history"])
    for layers in (16, 8, 4):
        add(f"v5-top{layers}-adamw", V5, "adamw", layers=layers, batch=4, accum=4,
            why=f"fits one {mem:.0f} GB GPU by training only the top {layers} of 34 blocks (frozen blocks need no "
                "gradients or optimizer state)",
            risks=["less capacity to change: earlier CPU runs trained 24 of 34 layers and moved dev, not unseen-v1"])
    add("v4-adamw", V4, "adamw", batch=4, accum=4, ckpt=False,
        why="fallback: the 100M model fits anything; full fine-tuning, many more steps per hour",
        risks=["a smaller model than the shipped v5: not the strongest baseline"])
    return out


def disk_needed_gb(candidate: dict) -> float:
    """Scratch disk one round needs: the live checkpoint and the one being written, each with its optimizer state."""
    p = candidate["model"]["params"]
    frac = 1.0 if not candidate.get("train_layers") else candidate["train_layers"] / candidate["model"]["n_layer"]
    state = {"adamw": 8, "muon": 4, "lion": 2}[candidate["optimizer"]]
    one = (p * 4 + p * frac * state) / 1e9
    return round(2.2 * one + 3.0, 1)


def steps_for_budget(seconds_available: float, seconds_per_step: float, *, round_minutes: float = 15.0,
                     min_steps: int = 40, max_steps: int = 600) -> dict:
    """How many steps one round gets and how many rounds the wall-clock budget allows, from MEASURED speed."""
    per_round = int(max(min_steps, min(max_steps, round_minutes * 60 / max(seconds_per_step, 1e-6))))
    round_seconds = per_round * seconds_per_step
    return {"steps_per_round": per_round, "round_seconds": round(round_seconds, 1),
            "rounds_in_budget": int(seconds_available // max(round_seconds, 1.0))}
