#!/usr/bin/env python
"""Run, or resume, the whole YCode Kaggle pipeline.

    python train.py --init-model /kaggle/input/ycode-lm-v5/ycode-lm-v5 [--repo /kaggle/input/ycode-code] [options]

The command is idempotent: running it again after an interruption continues from the last verified checkpoint
(``state/run_state.json`` and ``checkpoints/latest``). Nothing is printed that could contain a credential, and no
credential is ever read by this program.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def default_paths() -> tuple[Path, Path]:
    if Path("/kaggle/working").is_dir():
        # scratch (live training state, not saved with the notebook output): /kaggle/temp if it exists, else /tmp
        scratch = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path("/tmp")
        return Path("/kaggle/working/YCODE_KAGGLE_RUN"), scratch / "ycode_work"
    return Path("YCODE_KAGGLE_RUN_OUT").resolve(), Path("_ycode_work").resolve()


def parse(argv=None) -> argparse.Namespace:
    root, work = default_paths()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init-model", required=True, type=Path, help="the model to improve (read-only), e.g. ycode-lm-v5")
    p.add_argument("--v4-model", type=Path, help="ycode-lm-v4, used only by the fallback candidate")
    p.add_argument("--repo", help="directory that contains the `ycode` package (default: discovered)")
    p.add_argument("--root", type=Path, default=root, help="deliverables directory (persistent output)")
    p.add_argument("--work", type=Path, default=work, help="scratch directory for live training state")
    p.add_argument("--hours", type=float, default=8.5, help="wall-clock budget for the whole run")
    p.add_argument("--reserve-minutes", type=float, default=75, help="kept free for final evaluation and packaging")
    p.add_argument("--config", type=Path, help="JSON file of overrides for orchestrator.DEFAULT_CFG")
    p.add_argument("--external", type=Path, help="JSON list of attached-dataset specs (see dataset/README)")
    p.add_argument("--skip-pilots", action="store_true", help="no pilot rounds (pretraining LR, data arm, SFT LR)")
    p.add_argument("--skip-pretrain", action="store_true", help="instruction tuning only (no continued pretraining)")
    p.add_argument("--arm", choices=("production", "diverse"))
    p.add_argument("--lr", type=float)
    p.add_argument("--seed-base", type=int)
    p.add_argument("--experiment-id")
    p.add_argument("--sanity-only", action="store_true",
                   help="environment + short sanity check only (minutes); writes reports/sanity_report.md; exit 0 = passed")
    p.add_argument("--smoke", action="store_true",
                   help="developer check: tiny random CPU model made from --init-model's tokenizer, a few rounds, real evaluator on a few items")
    p.add_argument("--plan-only", action="store_true", help="print the environment and candidate configurations, then exit")
    return p.parse_args(argv)


def smoke_config(a, repo: Path) -> dict:
    """Settings for the developer smoke run: everything real except the model (tiny, random) and the amount of work."""
    import torch

    from ycode.lm.model import GPT, PRESETS, GPTConfig
    from ycode.lm.tokenizer import BPETokenizer
    from ycode.lm.train import save_checkpoint

    index = torch.load(a.init_model / "model.pt", map_location="cpu", weights_only=True)   # config + tokenizer, no weights
    tok = BPETokenizer.from_dict(index["tokenizer"])
    tiny = a.work / "smoke_model"
    if not (tiny / "model.pt").is_file():
        torch.manual_seed(0)
        save_checkpoint(tiny, GPT(GPTConfig(vocab_size=tok.vocab_size, **PRESETS["v4-tiny"])), tok, step=0, stage="sft",
                        val_loss=None)
    cand = {"id": "cpu-tiny", "model": {"name": "tiny", "params": 1, "n_layer": 5, "n_embd": 64, "block": 128}, "device": "cpu",
            "precision": "fp32", "optimizer": "adamw", "nproc": 0, "shard": False, "train_layers": None, "batch_size": 4,
            "grad_accum": 1, "grad_checkpoint": False, "est_gb": None, "why": "smoke", "risks": []}
    return {"init_model": str(tiny), "candidates": [cand], "steps_per_round": 6, "pretrain_steps_per_round": 6,
            "pretrain_max_rounds": 1, "pretrain_max_mb": 3.0, "main_max_rounds": 2, "eval_every_rounds": 1,
            "skip_pilots": True, "pretrain_pilot": False, "sanity_steps": 4, "eval_limit": 3, "manifest_sample_rounds": 0,
            "min_free_gb": 1.0, "bpb_max_chars": 8000, "wall_clock_hours": 1.0, "reserve_minutes": 1}


def main(argv=None) -> int:
    a = parse(argv)
    from ycode_kaggle import orchestrator, package, plan
    from ycode_kaggle.common import Log, git_commit, sha256_text, use_repo, write_json

    repo = use_repo(a.repo)
    log = Log(a.root / "logs" / "run.log")
    if a.plan_only:
        hw = plan.environment_report()
        print(json.dumps({"environment": hw, "candidates": [{k: c[k] for k in ("id", "est_gb", "why")} for c in plan.candidates(hw)]},
                         indent=2))
        return 0
    cfg = {"init_model": str(a.init_model), "wall_clock_hours": a.hours, "reserve_minutes": a.reserve_minutes,
           "skip_pilots": a.skip_pilots, "skip_pretrain": a.skip_pretrain}
    if a.v4_model:
        cfg["v4_model"] = str(a.v4_model)
    if a.config:
        cfg.update(json.loads(a.config.read_text()))
    if a.external:
        cfg["external"] = json.loads(a.external.read_text())
    for key, val in (("arm_override", a.arm), ("lr_override", a.lr), ("seed_base", a.seed_base), ("experiment_id", a.experiment_id)):
        if val is not None:
            cfg[key] = val
    builder = None
    if a.smoke:
        from ycode_kaggle import data as D

        cfg.update(smoke_config(a, repo))
        builder = D.build_quick
    run = orchestrator.Run(cfg, a.root, a.work, log=log, repo=repo, data_builder=builder)
    resolved = {**run.cfg, "git_commit": git_commit(repo), "repo": str(repo), "argv": sys.argv[1:],
                "config_sha256": sha256_text(json.dumps(run.cfg, sort_keys=True, default=str))}
    write_json(a.root / "config" / "training_config.json", resolved)
    log(f"experiment {run.state['experiment_id']}: starting or resuming (rounds done {run.state['rounds_done']})")
    if a.sanity_only:
        ok = run.run_sanity_only()
        print("\n" + (a.root / "reports" / "sanity_report.md").read_text() if (a.root / "reports" / "sanity_report.md").is_file()
              else "no sanity report was written: see reports/run_stopped.md")
        return 0 if ok else 2
    state = run.execute()
    device = (state.get("hardware") or {}).get("device", "cpu")
    package.finalize(a.root, HERE, device=device, log=log)
    log("done: " + (f"stopped early: {state['stopped']}" if state.get("stopped") else "all phases complete"))
    return 0 if not state.get("stopped") else 2


if __name__ == "__main__":
    sys.exit(main())
