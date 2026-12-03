#!/usr/bin/env python
"""Prepare the two Kaggle datasets as plain folders; nothing is uploaded and no credential is read.

    python make_bundle.py --repo /path/to/Code-agent --user YOUR_KAGGLE_USERNAME --out kaggle_datasets

Produces
  kaggle_datasets/ycode-code/        ycode-code.zip (the `ycode` package + these scripts) and dataset-metadata.json
  kaggle_datasets/ycode-lm-v5/       model.pt + the 103 model-*.pt shards at the TOP LEVEL, and dataset-metadata.json
  kaggle_datasets/BUNDLE_REPORT.txt  sizes, file counts, hashes and the git commit

The model is read from <repo>/models/ycode-lm-v5 (or --v5) and only copied/hard-linked: the original is never modified.
A flat layout (no subfolders) keeps Kaggle's upload tool and the notebook's file search simple.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ycode_kaggle.common import find_repo, sha256_file  # noqa: E402

EXPECTED_SHARDS = 103


def metadata(user: str, slug: str, title: str, description: str) -> dict:
    return {"title": title, "id": f"{user}/{slug}", "licenses": [{"name": "MIT"}], "description": description}


def git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, help="your Code-agent checkout (contains ycode/ and models/)")
    p.add_argument("--user", required=True, help="your Kaggle username (the part before the slash in a dataset URL)")
    p.add_argument("--out", type=Path, default=Path("kaggle_datasets"))
    p.add_argument("--v5", type=Path, help="override: the ycode-lm-v5 model folder")
    a = p.parse_args()
    repo = find_repo(str(a.repo) if a.repo else None)
    v5 = a.v5 or repo / "models" / "ycode-lm-v5"
    shards = sorted(v5.glob("model-*-of-*.pt"))
    if not (v5 / "model.pt").is_file() or len(shards) != EXPECTED_SHARDS:
        sys.exit(f"{v5}: expected model.pt and {EXPECTED_SHARDS} shards, found {len(shards)}. Is this the full ycode-lm-v5 folder "
                 "(git lfs / complete checkout)?")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # ---- code: one zip (flat dataset, nothing for Kaggle to mangle)
    code = out / "ycode-code"
    shutil.rmtree(code, ignore_errors=True)
    code.mkdir(parents=True)
    ignore = {"__pycache__"}
    skip_suffix = {".pyc", ".pt", ".bin", ".npy"}
    with zipfile.ZipFile(code / "ycode-code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for root_dir, rel in ((repo / "ycode", "ycode"), (HERE, "scripts")):
            for f in sorted(root_dir.rglob("*")):
                if f.is_file() and not (set(f.parts) & ignore) and f.suffix not in skip_suffix:
                    z.write(f, f"{rel}/{f.relative_to(root_dir).as_posix()}")
        for extra in ("pyproject.toml", "LICENSE"):
            if (repo / extra).is_file():
                z.write(repo / extra, extra)
    (code / "dataset-metadata.json").write_text(json.dumps(metadata(
        a.user, "ycode-code", "YCode code and training harness", "The ycode package and the Kaggle training harness (zip)."), indent=1))

    # ---- model: flat, hard-linked when possible (no extra disk), else copied
    model = out / "ycode-lm-v5"
    shutil.rmtree(model, ignore_errors=True)
    model.mkdir(parents=True)
    for f in [v5 / "model.pt", *shards] + [x for x in (v5 / "info.json", v5 / "README.md") if x.is_file()]:
        dst = model / f.name
        try:
            os.link(f, dst)
        except OSError:
            shutil.copy2(f, dst)
    (model / "dataset-metadata.json").write_text(json.dumps(metadata(
        a.user, "ycode-lm-v5", "YCode-LM v5 weights", "YCode-LM v5, 1.5B parameters, bf16 shards (model.pt + 103 shards)."), indent=1))

    # ---- report
    lines = [f"source repo: {repo}", f"git commit: {git(repo, 'rev-parse', 'HEAD')}",
             f"uncommitted changes in ycode/: {bool(git(repo, 'status', '--porcelain', '--', 'ycode'))}",
             f"ycode-code/ycode-code.zip: {(code / 'ycode-code.zip').stat().st_size / 1e6:.2f} MB, sha256 {sha256_file(code / 'ycode-code.zip')}",
             f"ycode-lm-v5/: {size_mb(model) / 1000:.2f} GB in {sum(1 for _ in model.iterdir())} files (model.pt sha256 "
             f"{sha256_file(model / 'model.pt')})"]
    (out / "BUNDLE_REPORT.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}\nnext: kaggle datasets create -p {code} && kaggle datasets create -p {model}   (see KAGGLE_GUIDE.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
