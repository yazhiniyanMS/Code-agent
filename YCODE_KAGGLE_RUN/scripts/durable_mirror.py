#!/usr/bin/env python
"""Copy a run's newest checkpoint and its small state files to durable disk on a fixed interval, under a free-space floor.

    python durable_mirror.py --src RUN_ROOT --dst DURABLE_DIR [--every-minutes 60] [--min-free-gb 5.0] [--once]
    python durable_mirror.py --src RUN_ROOT --dst DURABLE_DIR --restore     # after a restart: put it back

Used when the run's output lives on a fast but volatile disk (a RAM disk). Each tick copies ``state/ logs/ evaluation/
reports/ config/ dataset/`` and ONE checkpoint (the newest verified periodic slot, else ``latest``; weights only, no optimizer
state) into ``DST``. A copy is written beside the old one, verified against its hash manifest, then swapped in; it is skipped
(and logged) if the disk would fall below ``--min-free-gb``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ycode_kaggle.common import Log, dir_size_gb, free_gb, read_json, sha256_file, write_json  # noqa: E402

SMALL = ("state", "logs", "evaluation", "reports", "config", "dataset")


def newest_slot(src: Path) -> Path | None:
    per = src / "checkpoints" / "periodic"
    cands = sorted(per.glob("step_*"), key=lambda p: int(p.name.split("_")[1])) if per.is_dir() else []
    for p in reversed(cands + [src / "checkpoints" / "latest"]):
        m = read_json(p / "slot_manifest.json")
        if m and all((p / f).is_file() and sha256_file(p / f) == h for f, h in m["files"].items()):
            return p
    return None


def swap_in(staged: Path, dest: Path) -> None:
    old = dest.with_name(dest.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if dest.exists():
        dest.rename(old)
    staged.rename(dest)
    if old.exists():
        shutil.rmtree(old)


def tick(src: Path, dst: Path, floor: float, log: Log) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    small_gb = sum(dir_size_gb(src / d) for d in SMALL if (src / d).is_dir())
    if free_gb(dst) - 2 * small_gb < floor:
        log(f"mirror skipped: copying {small_gb:.2f} GB of state would leave less than {floor} GB free")
        return
    staged = dst / "files.staging"
    shutil.rmtree(staged, ignore_errors=True)
    for d in SMALL:
        if (src / d).is_dir():
            shutil.copytree(src / d, staged / d)
    swap_in(staged, dst / "files")
    slot = newest_slot(src)
    if slot is None:
        log("mirror: state copied; no verified checkpoint yet")
        return
    m = read_json(slot / "slot_manifest.json")
    done = read_json(dst / "checkpoint" / "slot_manifest.json") or {}
    if done.get("files", {}).get("model.pt") == m["files"].get("model.pt") and done.get("global_step") == m.get("global_step"):
        log(f"mirror: state copied; checkpoint step {m.get('global_step')} already on disk")
        return
    files = {f: h for f, h in m["files"].items() if f not in ("optim.pt", "sampler.json")}
    need = sum((slot / f).stat().st_size for f in files) / 1e9
    if free_gb(dst) - need < floor:
        log(f"mirror: checkpoint NOT copied: {need:.2f} GB would leave {free_gb(dst) - need:.2f} GB free (< {floor} GB floor)")
        return
    cstage = dst / "checkpoint.staging"
    shutil.rmtree(cstage, ignore_errors=True)
    cstage.mkdir()
    for f in files:
        (cstage / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(slot / f, cstage / f)
        if sha256_file(cstage / f) != files[f]:
            shutil.rmtree(cstage)
            log(f"mirror: hash mismatch copying {f}; old durable checkpoint kept")
            return
    write_json(cstage / "slot_manifest.json", {**m, "files": files, "mirrored_from": str(slot),
                                               "mirrored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    swap_in(cstage, dst / "checkpoint")
    log(f"mirror: checkpoint {slot.name} (step {m.get('global_step')}) copied to {dst / 'checkpoint'}; "
        f"{free_gb(dst):.2f} GB free")


def restore(src: Path, dst: Path, log: Log) -> None:
    """Put the durable copy back as the run's state and its `latest` slot (no optimizer state: Lion restarts its momentum)."""
    if not (dst / "files" / "state" / "run_state.json").is_file():
        sys.exit(f"nothing to restore in {dst}")
    src.mkdir(parents=True, exist_ok=True)
    for d in SMALL:
        if (dst / "files" / d).is_dir():
            shutil.copytree(dst / "files" / d, src / d, dirs_exist_ok=True)
    if (dst / "checkpoint" / "slot_manifest.json").is_file():
        target = src / "checkpoints" / "latest"
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(dst / "checkpoint", target)
    log(f"restored {dst} -> {src}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--every-minutes", type=float, default=60.0)
    p.add_argument("--min-free-gb", type=float, default=5.0)
    p.add_argument("--once", action="store_true")
    p.add_argument("--restore", action="store_true")
    p.add_argument("--stop-file", type=Path, help="exit when this file exists")
    a = p.parse_args()
    log = Log(a.dst.parent / (a.dst.name + "_mirror.log"))
    if a.restore:
        restore(a.src, a.dst, log)
        return 0
    while True:
        try:
            tick(a.src, a.dst, a.min_free_gb, log)
        except Exception as exc:  # noqa: BLE001 - the mirror must never take the run down
            log(f"mirror error: {exc!r}")
        if a.once or (a.stop_file and a.stop_file.exists()):
            return 0
        for _ in range(int(a.every_minutes * 60 // 10)):
            time.sleep(10)
            if a.stop_file and a.stop_file.exists():
                tick(a.src, a.dst, a.min_free_gb, log)
                return 0


if __name__ == "__main__":
    sys.exit(main())
