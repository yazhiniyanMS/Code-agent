"""Final packaging: load-test the exported best checkpoint with the existing inference pipeline, write the report,
copy the scripts and configuration, and write checksums. A checkpoint is reported complete only if it loaded and answered."""

from __future__ import annotations

import shutil
from pathlib import Path

from ycode_kaggle import report
from ycode_kaggle.ckpt import CheckpointManager
from ycode_kaggle.common import Log, dir_size_gb, read_json, sha256_file, write_json


def load_test(slot: Path, device: str) -> dict:
    """Load ``slot`` through ``ycode.lm.generate.LocalLM`` (what `ycode --local` uses) and generate an answer."""
    from ycode.lm.generate import LocalLM

    lm = LocalLM(slot, device=device)
    with lm.precision():
        answer = lm.chat([("user", "Write a Python function `add(a, b)` that returns a plus b.")], max_new_tokens=60,
                         temperature=0)
    return {"loaded": True, "params": lm.num_params, "device": lm.device, "sample_answer": answer[:300],
            "answered": bool(answer.strip())}


def finalize(root: Path, scripts_dir: Path, *, device: str, log: Log | None = None) -> dict:
    root = Path(root)
    log = log or Log()
    mgr = CheckpointManager(root / "checkpoints")
    out: dict = {"slots": {}}
    for name in ("best", "latest"):
        if not (root / "checkpoints" / name).is_dir():
            out["slots"][name] = {"present": False}
            continue
        entry = {"present": True, "verified": bool(mgr.usable(name)), "size_gb": round(dir_size_gb(root / "checkpoints" / name), 2)}
        try:
            entry["load_test"] = load_test(root / "checkpoints" / name, device)
        except Exception as exc:  # noqa: BLE001 - the report must say it failed, not crash
            entry["load_test"] = {"loaded": False, "error": repr(exc)[:400]}
        out["slots"][name] = entry
        log(f"export test of {name}: {entry['load_test'].get('loaded')}")
    write_json(root / "evaluation" / "export_test.json", out)
    state = read_json(root / "state" / "run_state.json", {}) or {}
    if state.get("source_sha256") and state.get("init_model"):
        from ycode_kaggle.common import sha256_dir

        now = sha256_dir(state["init_model"])
        write_json(root / "evaluation" / "source_unchanged.json", {
            "source": state["init_model"], "sha256_before": state["source_sha256"], "sha256_after": now,
            "unchanged": now == state["source_sha256"]})
        log(f"source model unchanged: {now == state['source_sha256']}")
    dst = root / "scripts"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(scripts_dir, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    cfg = read_json(root / "config" / "training_config.json")
    if cfg:
        write_json(root / "config" / "model_config.json", read_json(root / "checkpoints" / "best" / "info.json", {}) or {})
    (root / "reports").mkdir(exist_ok=True)
    (root / "reports" / "experiment_report.md").write_text(report.build(root))
    sums = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in sorted(root.rglob("*"))
            if p.is_file() and "checkpoints" not in p.parts and p.name != "SHA256SUMS"]
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return out
