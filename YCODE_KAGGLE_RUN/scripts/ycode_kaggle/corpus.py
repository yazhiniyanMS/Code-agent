"""Continued-pretraining corpus: installed Python code with a recorded licence per package, decontaminated.

Why this exists: the shipped v5 was grown from v4 and then pretrained for about 2.5M tokens (its model card). Fifty rounds of
instruction fine-tuning raised dev scores but not transfer to new tasks (unseen-v1 stayed at 2-5 / 53 from 100M to 1.5B
parameters in V6-V13). A GPU session can supply tens to hundreds of times more pretraining tokens than the CPU runs did.

What goes in (nothing is downloaded: this reads what is installed in the Kaggle image):
 * the Python standard library (PSF licence), without its `test` package;
 * installed packages whose metadata declares a permissive licence (MIT, BSD, Apache, PSF, ISC, ...). Packages with a
   copyleft licence (GPL family, MPL, CC-BY-SA, NC) or no declared licence are excluded and listed in the audit;
 * a few packages are held out for evaluation (bits per byte on code the model never trains on), chosen
   deterministically from the permissive ones;
 * any file containing a function that is, up to renaming, a reference solution of a benchmark, dev, unseen or suite
   item is dropped (the pretraining text was never audited for this before).

Limits, stated: decontamination here is exact up to renaming; a function that only behaves like an evaluation item is not
detected in pretraining text. The licence field is what the package declares, not legal advice.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import random
import re
import site
import sysconfig
from pathlib import Path

from ycode_kaggle import data as D
from ycode_kaggle.common import Log, sha256_file, write_json

PERMISSIVE_WORDS = ("mit", "bsd", "apache", "psf", "python software foundation", "isc", "unlicense", "zlib", "0bsd",
                    "cc0", "public domain", "hpnd", "bsl-1.0", "boost")
COPYLEFT_WORDS = ("gpl", "gnu", "lgpl", "agpl", "mpl", "mozilla", "eupl", "cc-by-sa", "cc-by-nc", "sspl", "commons clause")
HOLDOUT_PACKAGES = 6
HOLDOUT_MIN_KB = 150


def classify_license(meta: dict) -> tuple[str, str]:
    """('permissive' | 'copyleft' | 'unknown', evidence). Copyleft wins when both appear (dual licences are excluded)."""
    texts = [meta.get("License-Expression", ""), meta.get("License", "")[:300]] + [
        c for c in meta.get_all("Classifier", []) if c.startswith("License ::")] if hasattr(meta, "get_all") else []
    blob = " | ".join(t for t in texts if t).lower()
    if not blob.strip():
        return "unknown", ""
    if any(re.search(rf"(?<![a-z]){re.escape(w)}", blob) for w in COPYLEFT_WORDS):
        return "copyleft", blob[:120]
    if any(re.search(rf"(?<![a-z]){re.escape(w)}", blob) for w in PERMISSIVE_WORDS):
        return "permissive", blob[:120]
    return "unknown", blob[:120]


def top_levels(dist) -> list[str]:
    try:
        tl = dist.read_text("top_level.txt")
        if tl:
            return [x.strip() for x in tl.splitlines() if x.strip()]
    except Exception:  # noqa: BLE001
        pass
    names = set()
    for f in dist.files or []:
        parts = f.parts
        if parts and not parts[0].endswith((".dist-info", ".egg-info")) and parts[0] != "..":
            names.add(parts[0][:-3] if parts[0].endswith(".py") else parts[0])
    return sorted(names)


def license_audit() -> list[dict]:
    rows = []
    for dist in md.distributions():
        meta = dist.metadata
        if not meta or not meta.get("Name"):
            continue
        cls, ev = classify_license(meta)
        rows.append({"package": meta["Name"], "version": meta.get("Version"), "license_class": cls, "evidence": ev,
                     "top_level": top_levels(dist)})
    return sorted(rows, key=lambda r: r["package"].lower())


def choose_holdout(rows: list[dict], site_dirs: list[Path], *, n: int = HOLDOUT_PACKAGES,
                   min_kb: int = HOLDOUT_MIN_KB) -> list[str]:
    """Deterministic: permissive top-level packages ordered by a hash of their name, with enough code to measure bpb."""
    cands = []
    for r in rows:
        if r["license_class"] != "permissive":
            continue
        for pkg in r["top_level"]:
            for d in site_dirs:
                p = d / pkg
                if p.is_dir() and sum(f.stat().st_size for f in p.rglob("*.py")) >= min_kb * 1024:
                    cands.append(pkg)
                    break
    cands = sorted(set(cands), key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    return cands[:n]


def source_dirs() -> tuple[Path, list[Path]]:
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    sites = [Path(p) for p in dict.fromkeys(site.getsitepackages()) if Path(p).is_dir()]
    return stdlib, sites


def build_excludes(rows: list[dict], holdout: list[str]) -> list[str]:
    ex = ["*/test/*", "*/tests/*", "*/idle_test/*", "*/__pycache__/*"]
    for r in rows:
        if r["license_class"] != "permissive":
            for pkg in r["top_level"]:
                ex += [f"*/site-packages/{pkg}/*", f"*/site-packages/{pkg}.py"]
    for pkg in holdout:
        ex += [f"*/{pkg}/*", f"*/{pkg}.py"]
    return list(dict.fromkeys(ex))


def function_keys(text: str) -> list[str]:
    import ast

    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    keys = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and len(node.body) <= 12:      # evaluation items are short functions
            k = D._alpha_key(ast.unparse(node))
            if k:
                keys.append(k)
    return keys


def build_corpus(out_dir: Path, tokenizer: Path, *, max_mb: float = 1000.0, seed: int = 1337, log: Log | None = None,
                 sources: tuple[Path, list[Path]] | None = None, rows: list[dict] | None = None) -> dict:
    """Prepare ``out_dir`` for ``ycode.lm.cli train`` and write the audit. Deterministic given the installed packages."""
    from ycode.lm import data as ydata

    log = log or Log()
    stdlib, sites = sources or source_dirs()
    rows = rows if rows is not None else license_audit()
    holdout = choose_holdout(rows, sites)
    excludes = build_excludes(rows, holdout)
    keys = D.eval_reference_keys()
    dropped: list[dict] = []
    original = ydata.read_code_files

    def decontaminated(srcs, exclude=()):
        files = original(srcs, exclude=exclude)
        random.Random(seed).shuffle(files)
        kept, size = [], 0
        for path, text in files:
            if size >= max_mb * 1e6:
                break
            hit = next((keys[k] for k in function_keys(text) if k in keys), None)
            if hit:
                dropped.append({"file": str(path), "matches": hit})
                continue
            kept.append((path, text))
            size += len(text)
        return kept

    ydata.read_code_files = decontaminated
    try:
        info = ydata.prepare_dataset([stdlib, *sites], out_dir, tokenizer_path=tokenizer, exclude=excludes, max_mb=max_mb,
                                     seed=seed, log=lambda m: log("  corpus: " + m))
    finally:
        ydata.read_code_files = original
    held_paths = [d / p for d in sites for p in holdout if (d / p).is_dir()]
    manifest = {
        "sources": {"stdlib": str(stdlib), "stdlib_license": "PSF-2.0", "site_packages": [str(s) for s in sites]},
        "licence_policy": {"included": "permissive", "excluded": ["copyleft", "unknown"]},
        "packages": {c: sum(1 for r in rows if r["license_class"] == c) for c in ("permissive", "copyleft", "unknown")},
        "excluded_packages": sorted(r["package"] for r in rows if r["license_class"] != "permissive"),
        "holdout_packages": holdout, "holdout_paths": [str(p) for p in held_paths],
        "decontamination": {"dropped_files": len(dropped), "files": dropped[:200], "method": "alpha-renamed function equality "
                            "with every benchmark/dev/unseen/suite reference solution (functions of <= 12 statements)"},
        "prepare_info": {k: v for k, v in info.items() if k != "files"} if isinstance(info, dict) else {},
        "files_sha256": {n: sha256_file(out_dir / n) for n in ("train.bin", "val.bin", "tokenizer.json") if (out_dir / n).is_file()},
        "max_mb": max_mb, "seed": seed,
    }
    write_json(out_dir / "pretrain_manifest.json", manifest)
    return manifest


def holdout_texts(manifest: dict, max_chars: int = 600_000) -> list[str]:
    from ycode.lm.evaluate import load_heldout_texts

    paths = [Path(p) for p in manifest.get("holdout_paths", []) if Path(p).exists()]
    return load_heldout_texts(paths, max_chars=max_chars) if paths else []
