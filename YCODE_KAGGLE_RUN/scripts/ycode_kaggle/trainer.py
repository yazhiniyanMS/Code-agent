"""Run one training round as a subprocess of the repository's trainer, with GPU monitoring and result parsing."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from ycode_kaggle.common import Log, read_json, scrub


class GpuMonitor:
    """Samples ``nvidia-smi`` every ``interval`` seconds in a thread: utilization % and memory MB per sample."""

    def __init__(self, interval: float = 10.0, csv=None) -> None:
        self.interval, self.csv = interval, csv
        self.util: list[float] = []
        self.mem: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> tuple[float, float] | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10)
            rows = [tuple(float(x) for x in line.split(",")) for line in out.stdout.strip().splitlines() if line.strip()]
            return (sum(r[0] for r in rows) / len(rows), max(r[1] for r in rows)) if rows else None
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            s = self._sample()
            if s:
                self.util.append(s[0])
                self.mem.append(s[1])
                if self.csv:
                    self.csv.append({"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                     "gpu_util_pct": s[0], "gpu_mem_mb": s[1]})

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=15)

    def summary(self) -> dict:
        return {"samples": len(self.util), "util_mean": round(sum(self.util) / len(self.util), 1) if self.util else None,
                "mem_peak_mb": max(self.mem) if self.mem else None}


def train_command(cfg: dict, *, data: Path, init: Path, out: Path, steps: int, lr: float, seed: int, warmup: int,
                  save_interval: int | None, eval_iters: int = 20, init_optim: bool = False, repo: Path | None = None,
                  stage: str = "sft", anneal_mix: float | None = None) -> list[str]:
    """The ``ycode.lm.cli sft`` (or ``train``, for continued pretraining) command of one round."""
    launcher = [sys.executable]
    if cfg.get("shard") and cfg.get("nproc", 1) > 1:
        launcher = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={cfg['nproc']}"]
    cmd = launcher + ["-m", "ycode.lm.cli", "sft" if stage == "sft" else "train", "--data", str(data), "--init-from", str(init), "--out", str(out),
                      "--resume", "--steps", str(steps), "--warmup", str(warmup), "--batch-size", str(cfg["batch_size"]),
                      "--grad-accum", str(cfg["grad_accum"]), "--optimizer", cfg["optimizer"], "--lr", str(lr),
                      "--device", cfg["device"], "--precision", cfg["precision"], "--seed", str(seed),
                      "--eval-interval", str(max(1, steps)), "--eval-iters", str(eval_iters)]
    if cfg.get("optimizer") == "muon":
        cmd += ["--muon-lr", str(cfg.get("muon_lr", 0.003))]
    if save_interval:
        cmd += ["--save-interval", str(save_interval)]
    if cfg.get("train_layers"):
        cmd += ["--train-layers", str(cfg["train_layers"])]
    if cfg.get("shard") and cfg.get("nproc", 1) > 1:
        cmd.append("--shard")
    if cfg.get("grad_checkpoint"):
        cmd.append("--grad-checkpoint")
    if init_optim:
        cmd.append("--init-optim")
    if stage == "pretrain" and anneal_mix is not None:
        cmd += ["--anneal-mix", str(anneal_mix)]
    if cfg.get("seq_len"):
        cmd += ["--seq-len", str(cfg["seq_len"])]
    return cmd


def run_streaming(cmd: list[str], log_path: Path, *, cwd: Path, env: dict | None = None, tail_lines: int = 200,
                  timeout: float | None = None, log: Log | None = None) -> tuple[int, str]:
    """Run ``cmd``, writing its output (secrets scrubbed) to ``log_path``; return (exit code, tail)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tail: list[str] = []
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=cwd, env={**os.environ, **(env or {})}, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    with log_path.open("a") as f:
        for line in proc.stdout:
            line = scrub(line)
            f.write(line)
            f.flush()
            tail = (tail + [line])[-tail_lines:]
            if timeout and time.time() - t0 > timeout:
                proc.kill()
                tail.append(f"[killed: round exceeded {timeout:.0f} s]\n")
                break
    return proc.wait(), "".join(tail)


def classify_failure(tail: str) -> str:
    t = tail.lower()
    if "out of memory" in t or "cuda error: out of memory" in t:
        return "oom"
    if "non-finite" in t or "nan/inf" in t or "floatingpointerror" in t:
        return "non_finite"
    if "killed: round exceeded" in t:
        return "timeout"
    return "error"


def read_round(out: Path) -> dict:
    """metrics rows, validation loss and summary written by the trainer for one round."""
    rows = []
    mp = out / "metrics.jsonl"
    if mp.is_file():
        rows = [json.loads(line) for line in mp.read_text().splitlines() if line.strip()]
    log = read_json(out / "train_log.json", {}) or {}
    summary = log.get("summary", {})
    final = summary.get("final", {}) if summary else {}
    return {"rows": rows, "val_loss": final.get("val"), "train_loss_eval": final.get("train"),
            "summary": summary, "history": log.get("history", [])}
