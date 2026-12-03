"""Small shared helpers: repository discovery, atomic JSON, hashing, logging, secret scrubbing."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SECRET_PATTERNS = [re.compile(p) for p in (r"hf_[A-Za-z0-9]{20,}", r"KGAT_[A-Za-z0-9]{16,}", r"ghp_[A-Za-z0-9]{20,}",
                                           r"sk-[A-Za-z0-9]{20,}", r"(?i)(api[_-]?key|token|secret|password)\s*[=:]\s*\S{8,}")]


def scrub(text: str) -> str:
    """Remove anything that looks like a credential before it is written to a log."""
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def find_repo(explicit: str | None = None) -> Path:
    """The directory that contains the `ycode` package (attached dataset, a clone, or the working tree)."""
    candidates = [explicit, os.environ.get("YCODE_REPO")]
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        candidates += [str(p) for p in sorted(kaggle_input.glob("*")) if (p / "ycode" / "lm").is_dir()]
        candidates += [str(p.parent.parent) for p in sorted(kaggle_input.glob("*/*/ycode/lm"))]
    candidates += [str(Path.cwd() / "Code-agent"), str(Path.cwd())]
    here = Path(__file__).resolve()
    candidates += [str(p) for p in here.parents]
    for c in candidates:
        if c and (Path(c) / "ycode" / "lm" / "train.py").is_file():
            return Path(c).resolve()
    raise FileNotFoundError("cannot find the ycode package: set YCODE_REPO, attach the code dataset, or clone the repo")


def use_repo(explicit: str | None = None) -> Path:
    repo = find_repo(explicit)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    os.environ["YCODE_REPO"] = str(repo)
    return repo


def write_json(path: Path | str, obj, *, indent: int = 2) -> None:
    """Atomic: the file is either the old content or the new content, never half of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(json.dumps(obj, indent=indent, sort_keys=True, default=str))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path | str, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return default


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_dir(path: Path | str) -> str:
    """One hash over every file (relative name + content hash), in sorted order."""
    path = Path(path)
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file() and not p.name.endswith(".tmp")):
        h.update(str(f.relative_to(path)).encode())
        h.update(sha256_file(f).encode())
    return h.hexdigest()


def dir_size_gb(path: Path | str) -> float:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 1e9


def git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


class Log:
    """Timestamped log lines, echoed to stdout and appended to a file (secrets scrubbed)."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = scrub(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}Z] {msg}")
        print(line, flush=True)
        if self.path:
            with self.path.open("a") as f:
                f.write(line + "\n")


class CsvLog:
    """Append-only CSV with a fixed header (columns missing in a row are left empty)."""

    def __init__(self, path: Path | str, columns: list[str]) -> None:
        self.path, self.columns = Path(path), columns
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.is_file():
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(columns)

    def append(self, row: dict) -> None:
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow([row.get(c, "") for c in self.columns])


def free_gb(path: Path | str = ".") -> float:
    import shutil

    return shutil.disk_usage(path).free / 1e9
