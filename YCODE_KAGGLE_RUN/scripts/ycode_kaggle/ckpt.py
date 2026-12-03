"""Checkpoint slots: baseline, latest, best and periodic, each written atomically and verified by loading.

Layout under ``root`` (all slots are bf16, inference-loadable by the existing YCode pipeline)::

    baseline/            the starting model as evaluated (a verified copy or a pointer manifest)
    latest/              the newest verified checkpoint + optimizer.pt/sampler/run state to continue from
    best/                the best checkpoint by the selection metric
    periodic/step_N/     every Nth save, the newest ``keep_periodic`` kept

Rules (task spec section 9):
 * a slot is replaced only by a directory that was fully written and verified (hash manifest + load + finite
   weights + a finite forward pass); the old slot is deleted after the new one is in place;
 * a periodic checkpoint is pruned only after a newer one verified;
 * nothing here ever touches the source checkpoint directories (models/ stays read-only).
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from ycode_kaggle.common import Log, dir_size_gb, read_json, sha256_file, write_json

MANIFEST = "slot_manifest.json"


class CheckpointError(RuntimeError):
    pass


def verify_slot(slot: Path, *, forward: bool = True) -> dict:
    """Hash every file against the slot manifest, load the model, require finite weights and a finite loss.

    Returns the manifest. Raises CheckpointError on any mismatch (a truncated or overwritten file)."""
    import torch

    from ycode.lm.train import assert_finite_weights, load_checkpoint

    slot = Path(slot)
    manifest = read_json(slot / MANIFEST)
    if not manifest:
        raise CheckpointError(f"{slot}: no {MANIFEST}")
    for name, digest in manifest["files"].items():
        f = slot / name
        if not f.is_file():
            raise CheckpointError(f"{slot}: missing {name}")
        if sha256_file(f) != digest:
            raise CheckpointError(f"{slot}: {name} does not match its recorded hash")
    model, tok, payload = load_checkpoint(slot, "cpu", dtype=torch.bfloat16)
    try:
        assert_finite_weights(model)
        if forward:
            x = torch.randint(0, model.cfg.vocab_size, (1, min(16, model.cfg.block_size)))
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):  # bf16 weights run under autocast
                _, loss = model(x, x)
            if not torch.isfinite(loss):
                raise CheckpointError(f"{slot}: a forward pass gives a non-finite loss")
    finally:
        del model
    return manifest


def _manifest_for(slot: Path, meta: dict) -> dict:
    files = {p.relative_to(slot).as_posix(): sha256_file(p) for p in sorted(slot.rglob("*"))
             if p.is_file() and p.name != MANIFEST and not p.name.endswith(".tmp")}
    return {"files": files, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **meta}


class CheckpointManager:
    def __init__(self, root: Path | str, *, log: Log | None = None, keep_periodic: int = 1,
                 budget_gb: float = 17.0) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = log or Log()
        self.keep_periodic = keep_periodic
        self.budget_gb = budget_gb

    # ---------------------------------------------------------------- paths
    def slot(self, name: str) -> Path:
        return self.root / name

    def periodic_dirs(self) -> list[Path]:
        d = self.root / "periodic"
        return sorted(d.glob("step_*"), key=lambda p: int(p.name.split("_")[1])) if d.is_dir() else []

    def usable(self, name: str) -> dict | None:
        """The manifest of slot ``name`` if it verifies, else None (never raises)."""
        s = self.slot(name)
        if not s.is_dir():
            return None
        try:
            return verify_slot(s)
        except Exception as exc:  # noqa: BLE001 - any failure means "not usable"
            self.log(f"checkpoint slot {name} is not usable: {exc}")
            return None

    # ------------------------------------------------------------ atomic put
    def _install(self, staged: Path, dest: Path, meta: dict) -> dict:
        """staged -> dest. ``staged`` is complete; it is verified before it replaces anything."""
        write_json(staged / MANIFEST, _manifest_for(staged, meta))
        manifest = verify_slot(staged)
        old = dest.with_name(dest.name + ".old")
        if old.exists():
            shutil.rmtree(old)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            os.replace(dest, old)        # step 1: the previous slot is kept until the new one is in place
        os.replace(staged, dest)         # step 2: atomic rename on the same filesystem
        if old.exists():
            shutil.rmtree(old)           # step 3: only now is the previous slot deleted
        return manifest

    def put(self, name: str, source: Path, meta: dict, *, extra_files: dict[str, Path] | None = None,
            export: bool = True) -> dict:
        """Write slot ``name`` from a training/export directory. ``export`` converts to bf16 shards."""
        from ycode.lm.train import export_checkpoint

        dest = self.slot(name)
        staged = dest.with_name(dest.name + ".staging")
        if staged.exists():
            shutil.rmtree(staged)
        staged.mkdir(parents=True)
        try:
            if export:
                export_checkpoint(source, staged, dtype="bf16", max_shard_mb=1000.0)
            else:
                for p in Path(source).iterdir():
                    if p.is_file():
                        shutil.copy2(p, staged / p.name)
            for fname, src in (extra_files or {}).items():
                if src and Path(src).is_file():
                    shutil.copy2(src, staged / fname)
            return self._install(staged, dest, meta)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)
            raise

    def copy_slot(self, src: str, dst: str, meta: dict) -> dict:
        """best <- latest and the like: a verified copy, installed atomically."""
        s = self.slot(src)
        dest = self.slot(dst) if "/" not in dst else self.root / dst
        staged = dest.with_name(dest.name + ".staging")
        if staged.exists():
            shutil.rmtree(staged)
        shutil.copytree(s, staged, ignore=shutil.ignore_patterns(MANIFEST, "optim.pt", "sampler.json"))
        try:
            return self._install(staged, dest, meta)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)
            raise

    # ------------------------------------------------------------ high level
    def save_latest(self, train_dir: Path, meta: dict) -> dict:
        opt = Path(train_dir) / "optim.pt"
        # Optimizer state goes into the persistent output only when it is small (Lion/Muon at 1.5B: ~3 GB). AdamW's
        # (up to 12 GB) would blow Kaggle's ~20 GB output limit; a resume then re-warms the moments (the round restarts
        # with warmup anyway), which is stated in the report.
        extra = {"optim.pt": opt} if opt.is_file() and opt.stat().st_size <= 3.5e9 else {}
        manifest = self.put("latest", train_dir, meta, extra_files=extra)
        self.log(f"latest checkpoint saved and verified (step {meta.get('global_step')}, "
                 f"{dir_size_gb(self.slot('latest')):.2f} GB)")
        return manifest

    def save_best(self, meta: dict) -> dict:
        manifest = self.copy_slot("latest", "best", meta)
        self.log(f"best checkpoint updated (metric {meta.get('metric')}, step {meta.get('global_step')})")
        return manifest

    def save_periodic(self, meta: dict) -> None:
        step = int(meta["global_step"])
        self.copy_slot("latest", f"periodic/step_{step}", meta)
        dirs = self.periodic_dirs()
        # delete older periodic checkpoints only now that the new one verified
        for old in dirs[:-self.keep_periodic] if self.keep_periodic else dirs:
            shutil.rmtree(old, ignore_errors=True)
        self.log(f"periodic checkpoint step_{step} saved; kept {[p.name for p in self.periodic_dirs()]}")

    def enforce_budget(self) -> None:
        """Stay inside the output-storage limit: drop periodic checkpoints (never latest/best/baseline)."""
        while dir_size_gb(self.root) > self.budget_gb and self.periodic_dirs():
            victim = self.periodic_dirs()[0]
            self.log(f"checkpoint footprint {dir_size_gb(self.root):.1f} GB > {self.budget_gb} GB: removing {victim.name}")
            shutil.rmtree(victim)
        if dir_size_gb(self.root) > self.budget_gb:
            self.log(f"WARNING: checkpoint footprint {dir_size_gb(self.root):.1f} GB exceeds {self.budget_gb} GB "
                     "with only latest/best/baseline left")

    def restorable(self) -> tuple[str, Path] | None:
        """Where a run should restart from after a failure: latest if it verifies, else best, else newest periodic."""
        for name in ("latest", "best"):
            if self.usable(name):
                return name, self.slot(name)
        for p in reversed(self.periodic_dirs()):
            try:
                verify_slot(p)
                return p.name, p
            except Exception:  # noqa: BLE001
                continue
        return None
