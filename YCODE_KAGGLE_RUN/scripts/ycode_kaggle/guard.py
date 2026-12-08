"""Training health checks. Pure functions over the trainer's per-step metrics, so they can be tested without a GPU.

Each check returns a list of findings ``{"kind", "severity", "step", "detail"}``. ``fatal`` findings make the
orchestrator stop the round, restore the last verified checkpoint and (for divergence) lower the learning rate.
"""

from __future__ import annotations

import math
import statistics

LOSS_SPIKE_FACTOR = 3.0      # step loss above this many times the recent median ...
LOSS_SPIKE_ABS = 1.0         # ... and at least this far above it
GRAD_EXPLODE_FACTOR = 20.0   # gradient norm above this many times the recent median
WINDOW = 20
VANISH_NORM = 1e-7
VAL_DEGRADE = 1.10           # validation loss this many times the best
LOW_GPU_UTIL = 30.0          # mean percent over a round


def check_metrics(rows: list[dict], *, window: int = WINDOW) -> list[dict]:
    findings: list[dict] = []
    losses: list[float] = []
    norms: list[float] = []
    for r in rows:
        step, loss, gn = r.get("step"), r.get("loss"), r.get("grad_norm")
        if loss is None or not math.isfinite(loss):
            findings.append({"kind": "nan_loss", "severity": "fatal", "step": step, "detail": f"loss={loss}"})
            break
        if gn is not None and not math.isfinite(gn):
            findings.append({"kind": "nan_grad", "severity": "fatal", "step": step, "detail": f"grad_norm={gn}"})
            break
        if len(losses) >= 5:
            recent = losses[-window:]
            med = statistics.median(recent)
            if loss > LOSS_SPIKE_FACTOR * med and loss - med > LOSS_SPIKE_ABS:
                findings.append({"kind": "loss_spike", "severity": "fatal", "step": step,
                                 "detail": f"loss {loss:.3f} vs recent median {med:.3f}"})
                break
        if gn is not None and len(norms) >= 5:
            med_n = statistics.median(norms[-window:])
            if med_n > 0 and gn > GRAD_EXPLODE_FACTOR * med_n:
                findings.append({"kind": "grad_explosion", "severity": "fatal", "step": step,
                                 "detail": f"grad norm {gn:.3g} vs recent median {med_n:.3g}"})
                break
        losses.append(loss)
        if gn is not None:
            norms.append(gn)
    if norms and len(norms) >= 10 and statistics.median(norms[-10:]) < VANISH_NORM:
        findings.append({"kind": "vanishing_gradient", "severity": "warning", "step": rows[-1].get("step"),
                         "detail": f"median grad norm {statistics.median(norms[-10:]):.2e}"})
    return findings


def check_validation(val: float | None, best: float | None, history: list[float], *, patience: int = 3
                     ) -> list[dict]:
    """Overfitting / degradation from validation loss. ``history`` holds earlier rounds' validation losses."""
    out: list[dict] = []
    if val is None:
        return out
    if not math.isfinite(val):
        return [{"kind": "nan_val", "severity": "fatal", "step": None, "detail": f"val={val}"}]
    if best is not None and val > VAL_DEGRADE * best:
        out.append({"kind": "val_degradation", "severity": "fatal", "step": None,
                    "detail": f"val {val:.4f} is {val / best:.2f}x the best {best:.4f}"})
    tail = history[-patience:] + [val]
    if len(tail) > patience and all(b > a for a, b in zip(tail, tail[1:])):
        out.append({"kind": "overfitting", "severity": "warning", "step": None,
                    "detail": f"validation loss rose {patience} rounds in a row: {[round(v, 4) for v in tail]}"})
    return out


def check_throughput(rows: list[dict], gpu_util: list[float] | None, *, expected_tok_s: float | None = None
                     ) -> list[dict]:
    out: list[dict] = []
    if gpu_util and len(gpu_util) >= 5 and statistics.mean(gpu_util) < LOW_GPU_UTIL:
        out.append({"kind": "low_gpu_utilization", "severity": "warning", "step": None,
                    "detail": f"mean GPU utilization {statistics.mean(gpu_util):.0f}% (data loader or CPU bound?)"})
    if expected_tok_s and rows:
        got = rows[-1].get("tok_per_s")
        if got and got < 0.4 * expected_tok_s:
            out.append({"kind": "slow_training", "severity": "warning", "step": rows[-1].get("step"),
                        "detail": f"{got:.0f} tok/s, below 40% of the sanity-run speed {expected_tok_s:.0f}"})
    return out


def fatal(findings: list[dict]) -> bool:
    return any(f["severity"] == "fatal" for f in findings)


class EarlyStopper:
    """Stop on the selection metric, not epochs: no improvement of at least ``min_delta`` for ``patience`` evals."""

    def __init__(self, patience: int = 3, min_delta: float = 1.0) -> None:
        self.patience, self.min_delta = patience, min_delta
        self.best: float | None = None
        self.bad = 0

    def update(self, metric: float) -> tuple[bool, bool]:
        """Returns (improved, should_stop)."""
        if self.best is None or metric >= self.best + self.min_delta:
            self.best, self.bad = metric, 0
            return True, False
        self.bad += 1
        return False, self.bad >= self.patience

    def state(self) -> dict:
        return {"best": self.best, "bad": self.bad, "patience": self.patience, "min_delta": self.min_delta}

    def load(self, s: dict) -> None:
        self.best, self.bad = s.get("best"), s.get("bad", 0)
