#!/usr/bin/env python
"""Resume an interrupted run: prints where it stands, then continues exactly as `train.py` would.

    python resume.py --init-model PATH [same options as train.py]

Everything is read from ``<root>/state/run_state.json``; finished phases are skipped, the wall-clock budget counts the
time earlier sessions used, and training restarts from the newest checkpoint slot that verifies (latest, best, periodic).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402


def main(argv=None) -> int:
    a = train.parse(argv)
    from ycode_kaggle.ckpt import CheckpointManager
    from ycode_kaggle.common import read_json

    state = read_json(a.root / "state" / "run_state.json")
    if not state:
        print(f"no run state in {a.root}: this will start a new run")
    else:
        mgr = CheckpointManager(a.root / "checkpoints")
        found = mgr.restorable()
        print(json.dumps({"experiment_id": state["experiment_id"], "phases_done": sorted(state["phases"]),
                          "rounds_done": state["rounds_done"], "global_step": state["global_step"],
                          "hours_used": round(state.get("elapsed_seconds_prior", 0) / 3600, 2),
                          "restore_from": found[0] if found else None, "stopped": state.get("stopped")}, indent=2))
    return train.main(argv)


if __name__ == "__main__":
    sys.exit(main())
