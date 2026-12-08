"""One evaluation, used identically for the baseline and the trained checkpoint.

* the repository's own sets (bench, dev, unseen-v1) through ``ycode-lm eval`` and ``ycode.lm.experiment.scores``
  (official / clean / robust, explicit denominators, v5 error categories);
* the category suite A-G (`suite_v1`), greedy, 256 new tokens;
* syntax-valid rate of every extracted answer, held-out validation loss, inference speed and memory.

Decoding is greedy (temperature 0) everywhere, so a model scores the same every time it is evaluated on the same
device and precision. Selection during training uses ``selection_metric`` (dev clean + unseen-v1); the benchmark
and the suite are reported, never used to choose.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import time
from pathlib import Path

from ycode_kaggle import suite_v1
from ycode_kaggle.common import Log, read_json, write_json

REPO_SETS = (("dev", "dev"), ("unseen", "unseen"), ("bench", "both"))  # (name, --problems value)
SUITE_MAX_TOKENS = 256


def syntax_valid(code: str) -> bool:
    try:
        ast.parse(code)
        return bool(code.strip())
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False


def run_repo_set(model: Path, name: str, problems: str, out_dir: Path, device: str, log: Log, *,
                 limit: int | None = None, timeout: float = 3 * 3600) -> dict:
    """``ycode-lm eval`` in a subprocess (the same code path the project's recorded scores came from)."""
    from ycode.lm.experiment import scores
    from ycode_kaggle.common import use_repo

    repo = use_repo()
    out_dir.mkdir(parents=True, exist_ok=True)
    answers = out_dir / f"{name}.jsonl"
    cmd = [sys.executable, "-u", "-m", "ycode.lm.cli", "eval", "--model", str(model), "--problems", problems,
           "--device", device, "--answers-out", str(answers)]
    if limit:
        cmd += ["--limit", str(limit)]
    t0 = time.time()
    with (out_dir / f"{name}.log").open("w") as f:
        proc = subprocess.run(cmd, cwd=repo, stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                              env={**__import__("os").environ, "PYTHONPATH": str(repo)})
    if proc.returncode != 0:
        raise RuntimeError(f"evaluation of {name} failed (exit {proc.returncode}); see {out_dir / (name + '.log')}")
    s = scores(answers, "dev" if name == "dev" else name, classify=False)
    rows = [json.loads(line) for line in answers.read_text().splitlines() if line.strip()]
    s["syntax_valid"] = sum(syntax_valid(r.get("code", "")) for r in rows)
    s["answers"] = len(rows)
    s["seconds"] = round(time.time() - t0, 1)
    log(f"  {name}: {s['points']}/{s['of']} (clean {s['clean']}/{s['clean_of']}), syntax-valid {s['syntax_valid']}/{len(rows)}")
    return s


def run_suite(model: Path, out_dir: Path, device: str, log: Log, *, limit: int | None = None) -> dict:
    from ycode.lm.evaluate import extract_code, run_tests
    from ycode.lm.generate import LocalLM

    out_dir.mkdir(parents=True, exist_ok=True)
    lm = LocalLM(model, device=device)
    items = suite_v1.items()
    if limit:
        items = items[:limit]
    rows, per_cat = [], {}
    t0 = time.time()
    with lm.precision():
        for it in items:
            answer = lm.chat([("user", it.prompt)], max_new_tokens=SUITE_MAX_TOKENS, temperature=0)
            code = extract_code(answer)
            ok = run_tests(code, it.tests)
            rows.append({"cat": it.cat, "name": it.name, "prompt": it.prompt, "answer": answer, "code": code,
                         "pass": ok, "syntax_valid": syntax_valid(code)})
            c = per_cat.setdefault(it.cat, {"pass": 0, "of": 0, "syntax_valid": 0})
            c["of"] += 1
            c["pass"] += ok
            c["syntax_valid"] += rows[-1]["syntax_valid"]
    (out_dir / "suite.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    total = sum(c["pass"] for c in per_cat.values())
    n = sum(c["of"] for c in per_cat.values())
    log(f"  suite: {total}/{n}  " + " ".join(f"{k}:{v['pass']}/{v['of']}" for k, v in sorted(per_cat.items())))
    return {"suite": suite_v1.SUITE_VERSION, "points": total, "of": n,
            "syntax_valid": sum(c["syntax_valid"] for c in per_cat.values()), "per_category": per_cat,
            "passed": sorted(f"{r['cat']}:{r['name']}" for r in rows if r["pass"]),
            "seconds": round(time.time() - t0, 1)}


def heldout_loss(model: Path, data_dir: Path, device: str, *, iters: int = 40, batch: int = 4, seed: int = 4242) -> dict:
    """Answer-token loss on a fixed held-out dataset (never trained on): same batches for every model."""
    import torch

    from ycode.lm.precision import resolve
    from ycode.lm.train import SFTData, TrainConfig, estimate_loss, load_checkpoint, pick_device

    dev = pick_device(device)
    plan = resolve("auto", dev, policy="memory")
    model_obj, tok, _ = load_checkpoint(Path(model), dev, dtype=plan.dtype if plan.autocast else None)
    data = SFTData(Path(data_dir), min(model_obj.cfg.block_size, 1024), batch, dev, pad_id=tok.eot_id, val_fraction=0.99,
                   pack=True, seed=0)
    cfg = TrainConfig(stage="sft", eval_iters=iters)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        loss = estimate_loss(model_obj, data, cfg, gen, plan.context())["val"]
    return {"val_loss": loss, "iters": iters, "batch": batch, "seed": seed}


def bpb_of(model: Path, texts: list[str], device: str, *, max_tokens: int = 200_000) -> dict:
    """Bits per UTF-8 byte on held-out code (never trained on): the pretraining-stage metric."""
    from ycode.lm.evaluate import bits_per_byte
    from ycode.lm.generate import LocalLM

    lm = LocalLM(model, device=device)
    with lm.precision(), __import__("torch").no_grad():
        value = bits_per_byte(lm.model, lm.tokenizer, texts, device=lm.device, max_tokens=max_tokens)
    return {"bits_per_byte": value, "files": len(texts), "max_tokens": max_tokens}


def inference_stats(model: Path, device: str, *, new_tokens: int = 128) -> dict:
    import torch

    from ycode.lm.generate import LocalLM

    lm = LocalLM(model, device=device)
    prompt = "Write a Python function `is_even(n)` that returns True if n is even."
    if lm.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    with lm.precision():
        lm.chat([("user", prompt)], max_new_tokens=8, temperature=0)  # warm-up
        t0 = time.time()
        text = lm.chat([("user", prompt)], max_new_tokens=new_tokens, temperature=0)
        dt = time.time() - t0
    n_tok = len(lm.tokenizer.encode(text)) if text else 0
    out = {"params": lm.num_params, "device": lm.device, "precision": lm.plan.record(),
           "tokens_per_second": round(n_tok / dt, 2) if dt > 0 and n_tok else None, "generated_tokens": n_tok}
    if lm.device.startswith("cuda"):
        out["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 1e6)
    return out


def evaluate_model(model: Path, out_dir: Path, *, device: str, data_val: Path | None, log: Log,
                   sets: tuple[str, ...] = ("dev", "unseen", "bench"), suite: bool = True,
                   limit: int | None = None, speed: bool = True, bpb_texts: list[str] | None = None) -> dict:
    """Everything, written to ``out_dir/results.json`` (atomically). Resumable: finished parts are reused."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"
    res = read_json(res_path, {}) or {}
    res.setdefault("model", str(model))
    manifest = read_json(Path(model) / "slot_manifest.json") or read_json(Path(model) / "info.json") or {}
    res["model_info"] = {"step": manifest.get("global_step", manifest.get("step")), "params": manifest.get("params")}
    for name, problems in REPO_SETS:
        if name in sets and name not in res:
            res[name] = run_repo_set(model, name, problems, out_dir, device, log, limit=limit)
            write_json(res_path, res)
    if suite and "suite" not in res:
        res["suite"] = run_suite(model, out_dir, device, log, limit=limit)
        write_json(res_path, res)
    if data_val and "heldout" not in res:
        res["heldout"] = heldout_loss(model, data_val, device)
        log(f"  held-out loss {res['heldout']['val_loss']:.4f}")
        write_json(res_path, res)
    if bpb_texts and "bpb" not in res:
        res["bpb"] = bpb_of(model, bpb_texts, device)
        log(f"  held-out bits per byte {res['bpb']['bits_per_byte']:.4f}")
        write_json(res_path, res)
    if speed and "inference" not in res:
        res["inference"] = inference_stats(model, device)
        write_json(res_path, res)
    res["selection_metric"] = selection_metric(res)
    write_json(res_path, res)
    return res


def selection_metric(res: dict) -> float | None:
    """The primary metric of the repository: dev clean + unseen-v1 (bench and suite are never used to choose)."""
    if "dev" not in res or "unseen" not in res:
        return None
    return float(res["dev"]["clean"] + res["unseen"]["points"])


def compare(baseline: dict, trained: dict) -> dict:
    """Per-metric change and per-item regressions between two ``evaluate_model`` results."""
    rows = []

    def add(label, b, t, higher_is_better=True):
        if b is None or t is None:
            return
        rows.append({"metric": label, "baseline": b, "trained": t, "change": round(t - b, 6),
                     "better": (t > b) if higher_is_better else (t < b)})

    for s in ("dev", "unseen", "bench"):
        if s in baseline and s in trained:
            add(f"{s} official /{trained[s]['of']}", baseline[s]["points"], trained[s]["points"])
            add(f"{s} clean /{trained[s]['clean_of']}", baseline[s]["clean"], trained[s]["clean"])
            add(f"{s} syntax-valid /{trained[s]['answers']}", baseline[s]["syntax_valid"], trained[s]["syntax_valid"])
    if "suite" in baseline and "suite" in trained:
        add(f"suite /{trained['suite']['of']}", baseline["suite"]["points"], trained["suite"]["points"])
        add("suite syntax-valid", baseline["suite"]["syntax_valid"], trained["suite"]["syntax_valid"])
        for c in suite_v1.CATEGORIES:
            b, t = baseline["suite"]["per_category"].get(c), trained["suite"]["per_category"].get(c)
            if b and t:
                add(f"suite {c} {suite_v1.CATEGORIES[c]} /{t['of']}", b["pass"], t["pass"])
    if "heldout" in baseline and "heldout" in trained:
        add("held-out validation loss", baseline["heldout"]["val_loss"], trained["heldout"]["val_loss"], False)
    if "bpb" in baseline and "bpb" in trained:
        add("held-out bits per byte (code never trained on)", baseline["bpb"]["bits_per_byte"], trained["bpb"]["bits_per_byte"], False)
    if "inference" in baseline and "inference" in trained:
        add("inference tokens/s", baseline["inference"].get("tokens_per_second"), trained["inference"].get("tokens_per_second"))
    regressions, improvements = [], []
    for s in ("dev", "unseen", "bench"):
        if s in baseline and s in trained:
            b, t = set(baseline[s]["passed"]), set(trained[s]["passed"])
            regressions += [f"{s}:{x}" for x in sorted(b - t)]
            improvements += [f"{s}:{x}" for x in sorted(t - b)]
    if "suite" in baseline and "suite" in trained:
        b, t = set(baseline["suite"]["passed"]), set(trained["suite"]["passed"])
        regressions += [f"suite:{x}" for x in sorted(b - t)]
        improvements += [f"suite:{x}" for x in sorted(t - b)]
    passed_before = sum(len(baseline[s]["passed"]) for s in ("dev", "unseen", "bench") if s in baseline)
    passed_before += len(baseline["suite"]["passed"]) if "suite" in baseline else 0
    return {"rows": rows, "regressions": regressions, "improvements": improvements,
            "regression_rate": round(len(regressions) / passed_before, 4) if passed_before else None,
            "selection_metric": {"baseline": baseline.get("selection_metric"), "trained": trained.get("selection_metric")}}


def render_comparison(cmp: dict) -> str:
    lines = ["| Metric | Baseline | New model | Change |", "| --- | ---: | ---: | ---: |"]
    for r in cmp["rows"]:
        lines.append(f"| {r['metric']} | {r['baseline']:.4g} | {r['trained']:.4g} | {r['change']:+.4g} |")
    lines += ["", f"Items that passed before and fail now (regressions): {len(cmp['regressions'])}"
              + (f" ({cmp['regression_rate']:.1%} of the baseline's passes)" if cmp["regression_rate"] is not None else ""),
              f"Items that fail before and pass now: {len(cmp['improvements'])}"]
    return "\n".join(lines)
