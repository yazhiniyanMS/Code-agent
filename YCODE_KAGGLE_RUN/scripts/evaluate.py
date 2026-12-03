#!/usr/bin/env python
"""Evaluate one model (or compare two) under the run's fixed conditions.

    python evaluate.py --model PATH --out DIR [--sets dev unseen bench] [--no-suite] [--val-data DIR]
    python evaluate.py --compare BASELINE_RESULTS.json TRAINED_RESULTS.json

Greedy decoding, the repository's scoring (`ycode.lm.evalsets`), the category suite A-G, held-out loss, speed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--repo")
    p.add_argument("--device", default="auto")
    p.add_argument("--sets", nargs="*", default=["dev", "unseen", "bench"])
    p.add_argument("--no-suite", action="store_true")
    p.add_argument("--no-speed", action="store_true")
    p.add_argument("--val-data", type=Path, help="a dataset directory for the held-out loss (see data.build_validation)")
    p.add_argument("--limit", type=int, help="smoke test: first N items of each set")
    p.add_argument("--compare", nargs=2, type=Path)
    a = p.parse_args(argv)
    from ycode_kaggle import evals
    from ycode_kaggle.common import Log, read_json, use_repo

    use_repo(a.repo)
    if a.compare:
        cmp = evals.compare(read_json(a.compare[0]), read_json(a.compare[1]))
        print(evals.render_comparison(cmp))
        return 0
    if not (a.model and a.out):
        p.error("--model and --out are required")
    res = evals.evaluate_model(a.model, a.out, device=a.device, data_val=a.val_data, log=Log(), sets=tuple(a.sets),
                               suite=not a.no_suite, limit=a.limit, speed=not a.no_speed)
    print(json.dumps({k: res[k] for k in res if k in ("selection_metric",)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
