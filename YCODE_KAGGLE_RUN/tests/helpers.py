"""Shared test fixtures: a tiny random YCode model, quick data builder, a scripted evaluator."""

from __future__ import annotations

import os
from pathlib import Path

# extracted from models/ycode-lm-v4 by conftest.py (the production 8192-token tokenizer)
TOKENIZER = Path(os.environ.get("YCODE_TEST_TOKENIZER", "/tmp/ycode_test_tokenizer.json"))

CPU_CANDIDATE = {"id": "cpu-tiny", "model": {"name": "tiny", "params": 1, "n_layer": 2, "n_embd": 64, "block": 128},
                 "device": "cpu", "precision": "fp32", "optimizer": "adamw", "nproc": 0, "shard": False,
                 "train_layers": None, "batch_size": 4, "grad_accum": 1, "grad_checkpoint": False, "est_gb": None,
                 "why": "test", "risks": []}


def make_tiny_model(path: Path, seed: int = 0) -> Path:
    import torch

    from ycode.lm.model import GPT, PRESETS, GPTConfig
    from ycode.lm.tokenizer import BPETokenizer
    from ycode.lm.train import save_checkpoint

    torch.manual_seed(seed)
    tok = BPETokenizer.load(TOKENIZER)
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, **PRESETS["v4-tiny"]))
    save_checkpoint(path, model, tok, step=0, stage="sft", val_loss=None)
    return path


def _quick_build(out_dir, seed, tokenizer, options, n=160):
    """Module-level so it can be pickled into the prefetch process."""
    from ycode_kaggle import data as D

    return D.build_small(Path(out_dir), seed, Path(tokenizer), options, n=n)


def quick_builder(n: int = 160):
    import functools

    return functools.partial(_quick_build, n=n)


def scripted_evaluator(metrics: list[float], calls: list | None = None, bpb: float = 1.5):
    """An evaluator returning a scripted selection metric per call (so selection logic can be tested)."""
    it = iter(metrics)
    last = [metrics[-1]]

    def evaluate(model, out_dir, *, device, data_val, log, sets=("dev", "unseen", "bench"), suite=True, limit=None,
                 speed=True, **kw):
        m = next(it, last[0])
        if calls is not None:
            calls.append((str(model), tuple(sets)))
        res = {"selection_metric": m, "model": str(model),
               "dev": {"points": int(m), "of": 62, "clean": int(m), "clean_of": 44, "passed": [f"write:a{i}" for i in range(int(m))],
                       "syntax_valid": 40, "answers": 62},
               "unseen": {"points": 0, "of": 53, "clean": 0, "clean_of": 53, "passed": [], "syntax_valid": 30, "answers": 53},
               "heldout": {"val_loss": 1.0 / (1 + m)}}
        if "bench" in sets:
            res["bench"] = {"points": 1, "of": 65, "clean": 1, "clean_of": 61, "passed": ["write:z"], "syntax_valid": 50,
                            "answers": 65}
        if suite:
            res["suite"] = {"suite": "x", "points": 2, "of": 49, "syntax_valid": 20, "passed": ["A:area_rectangle"],
                            "per_category": {c: {"pass": 0, "of": 7, "syntax_valid": 3} for c in "ABCDEFG"}}
        if speed:
            res["inference"] = {"tokens_per_second": 10.0}
        if kw.get("bpb_texts"):
            res["bpb"] = {"bits_per_byte": bpb}
        out_dir.mkdir(parents=True, exist_ok=True)
        return res

    return evaluate


def corpus_fixture(tmp_path: Path):
    """A tiny, licence-tagged corpus source: a few stdlib files, plus one 'package' large enough to be held out."""
    import shutil
    import sysconfig

    from ycode_kaggle import corpus as C

    std = Path(sysconfig.get_paths()["stdlib"])
    stdlib = tmp_path / "stdlib"
    stdlib.mkdir()
    for name in ("textwrap", "string", "bisect", "heapq", "fnmatch", "shlex", "colorsys", "copy", "pprint", "queue", "glob",
                 "stat", "fractions", "statistics", "random", "datetime", "calendar", "csv", "enum", "operator"):
        if (std / f"{name}.py").is_file():
            shutil.copy(std / f"{name}.py", stdlib / f"{name}.py")
    site = tmp_path / "site"
    (site / "holdpkg").mkdir(parents=True)
    for name in ("argparse", "typing"):
        shutil.copy(std / f"{name}.py", site / "holdpkg" / f"{name}.py")
    rows = [{"package": "holdpkg", "version": "1", "license_class": "permissive", "evidence": "mit", "top_level": ["holdpkg"]}]

    def build(out, tok, *, max_mb, log):
        return C.build_corpus(out, Path(tok), max_mb=max_mb, log=log, sources=(stdlib, [site]), rows=rows)

    return build
