#!/usr/bin/env python
"""Write ``ycode_kaggle_run.ipynb``.

    python make_notebook.py [--out ../ycode_kaggle_run.ipynb]

Cells: (1) settings + environment diagnostics, (2) find the code and the model, (3) optional restore of an earlier session,
(4) the sanity check (always), (5) the full run (only if MODE == "full" AND the sanity check passed), (6) reports + outputs.
The notebook never raises on a failed check: it prints the report and ends cleanly, so Kaggle keeps the output of the version.
No credential is read or printed and no internet is needed. YCODE_EXTRA_ARGS / YCODE_ALLOW_CPU exist only so the notebook
can be exercised without a GPU during development.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CELLS = [
    ("markdown", """# YCode-LM overnight run (Kaggle GPU)

**Two steps. Do not skip step 1.**

1. `MODE = "sanity"` (the default below): run all cells. About 10-20 minutes. It prints the hardware, then runs a short real
   training check (model loads, batches, loss, gradients, weight update, validation, checkpoint save/load, resume) and ends with
   **SANITY PASSED** or **SANITY FAILED** plus a report. Nothing long is started.
2. Only after PASSED: change `MODE = "full"` and **Save Version -> Save & Run All (Commit)**. The full run repeats the check
   (a new Kaggle session keeps nothing from the old one) and then trains until the wall-clock budget `HOURS` is used.

Settings -> Accelerator: a GPU. Add as inputs: the datasets `ycode-code` and `ycode-lm-v5`. Internet may stay off.
"""),
    ("code", """# ================= CELL 1: SETTINGS + ENVIRONMENT DIAGNOSTICS (run this first) =================
MODE = "sanity"      # "sanity" = check only.  "full" = check, then the long run (only if the check passed).
HOURS = 8.0          # wall-clock budget of the FULL run. Must be LESS than your Kaggle session limit (9 h or 12 h: check yours).
RESERVE_MIN = 75     # kept free inside HOURS for the final evaluation and packaging

import os, sys, subprocess, json, glob, shutil, time, zipfile
ROOT = "/kaggle/working/YCODE_KAGGLE_RUN"                       # saved as the notebook's output (download it)
WORK = "/kaggle/temp/ycode_work" if os.path.isdir("/kaggle/temp") else "/tmp/ycode_work"   # scratch: NOT saved
EXTRA = os.environ.get("YCODE_EXTRA_ARGS", "").split()           # development only
ALLOW_CPU = os.environ.get("YCODE_ALLOW_CPU") == "1"             # development only
os.makedirs(WORK, exist_ok=True); os.makedirs(ROOT, exist_ok=True)

print("python", sys.version.split()[0])
print(subprocess.run("nvidia-smi", shell=True, capture_output=True, text=True).stdout or "nvidia-smi: not available")
import torch
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| gpus", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {p.name}, {p.total_memory/1e9:.1f} GB, capability {p.major}.{p.minor}, native bf16: {p.major >= 8}")
try:
    mem = {l.split(":")[0]: l.split(":")[1].split()[0] for l in open("/proc/meminfo")}
    print(f"RAM total {int(mem['MemTotal'])/1e6:.1f} GB, available {int(mem['MemAvailable'])/1e6:.1f} GB")
except Exception as e:
    print("RAM: unknown", e)
for d in ("/kaggle/working", "/kaggle/temp", "/tmp"):
    if os.path.isdir(d):
        t, u, f = shutil.disk_usage(d); print(f"disk {d}: free {f/1e9:.0f} GB of {t/1e9:.0f} GB")
print("inputs attached:")
for d in sorted(glob.glob("/kaggle/input/*"))[:20]:
    print("  ", d, [os.path.basename(x) for x in sorted(glob.glob(d + "/*"))[:6]])
tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
if tv < (2, 4):
    print("WARNING: torch", torch.__version__, "is older than 2.4; the harness was written against 2.14. Expect API errors.")
if not torch.cuda.is_available() and not ALLOW_CPU:
    print("NO GPU: Settings -> Accelerator -> choose a GPU, then restart the session. Stopping here.")
    GPU_OK = False
else:
    GPU_OK = True
print("GPU_OK =", GPU_OK, "| MODE =", MODE, "| HOURS =", HOURS)
"""),
    ("code", """# ================= CELL 2: FIND THE CODE AND THE MODEL =================
def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    return hits[0] if hits else None

CODE = None
if GPU_OK or ALLOW_CPU:
    # (a) code dataset already unpacked (Kaggle usually extracts uploaded zips) or uploaded as folders
    hit = find("/kaggle/input/**/ycode/lm/train.py")
    if hit:
        CODE = os.path.dirname(os.path.dirname(os.path.dirname(hit)))
    else:   # (b) the zip itself
        z = find("/kaggle/input/**/ycode-code.zip")
        if z:
            CODE = "/kaggle/temp/ycode_code" if os.path.isdir("/kaggle/temp") else "/tmp/ycode_code"
            shutil.rmtree(CODE, ignore_errors=True)
            zipfile.ZipFile(z).extractall(CODE)
    EXPECT = int(os.environ.get("YCODE_EXPECT_SHARDS", "103"))       # ycode-lm-v5 has 103 shards (development: 0)
    MODEL = None
    for cand in sorted(glob.glob("/kaggle/input/**/model.pt", recursive=True)):
        d = os.path.dirname(cand)
        if "ycode-lm-v4" not in d and len(glob.glob(os.path.join(d, "model-*-of-*.pt"))) == EXPECT:   # v4 is the separate fallback
            MODEL = d; break
    V4 = next((os.path.dirname(c) for c in sorted(glob.glob("/kaggle/input/**/model.pt", recursive=True))
               if "ycode-lm-v4" in c), None)
    SCRIPTS = os.path.join(CODE, "scripts") if CODE else None
    print({"code": CODE, "model": MODEL, "v4_fallback": V4, "scripts": SCRIPTS})
    problems = []
    if not CODE: problems.append("code not found: attach the dataset that contains ycode-code.zip (or the ycode/ folder)")
    if CODE and not os.path.isfile(os.path.join(SCRIPTS, "train.py")): problems.append("scripts/train.py missing inside the code dataset")
    if not MODEL: problems.append(f"model not found: attach the dataset whose top level holds model.pt and exactly {EXPECT} model-*.pt shards (ycode-lm-v5)")
    if MODEL:
        print("model files:", len(glob.glob(os.path.join(MODEL, "model-*-of-*.pt"))), "shards + model.pt")
    for p in problems: print("PROBLEM:", p)
    FILES_OK = not problems
else:
    FILES_OK = False
print("FILES_OK =", FILES_OK)
"""),
    ("code", """# ================= CELL 3: (only when continuing an earlier session) restore its saved state =================
# Attach the earlier version's OUTPUT as a dataset (Add Input -> Your Work / Notebook Output). Skipped otherwise.
prev = find("/kaggle/input/**/state/run_state.json")
if FILES_OK and prev and not os.path.exists(os.path.join(ROOT, "state", "run_state.json")):
    src = os.path.dirname(os.path.dirname(prev))
    shutil.copytree(src, ROOT, dirs_exist_ok=True, ignore=shutil.ignore_patterns("periodic", "scripts"))
    print("restored the previous run from", src, "->", ROOT)
else:
    print("no earlier state to restore" if not prev else "state already present; not overwritten")
"""),
    ("code", """# ================= CELL 4: SANITY CHECK (always runs; stops everything below if it fails) =================
def run_stream(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()

SANITY_OK = False
if FILES_OK:
    base = [sys.executable, os.path.join(SCRIPTS, "train.py"), "--init-model", MODEL, "--repo", CODE,
            "--root", ROOT, "--work", WORK, "--hours", str(HOURS), "--reserve-minutes", str(RESERVE_MIN)]
    if V4: base += ["--v4-model", V4]
    base += EXTRA
    rc = run_stream(base + ["--sanity-only"])
    SANITY_OK = (rc == 0)
print("\\n==========  SANITY", "PASSED" if SANITY_OK else "FAILED", "==========")
if not SANITY_OK:
    for f in ("reports/sanity_report.md", "reports/run_stopped.md"):
        fp = os.path.join(ROOT, f)
        if os.path.exists(fp): print(open(fp).read())
    print("Do not start the full run. Fix the cause above (or send me reports/sanity_report.md and the logs/sanity_logs folder).")
"""),
    ("code", """# ================= CELL 5: FULL RUN (only if MODE == "full" and the sanity check passed) =================
RUN_RC = None
if MODE != "full":
    print('MODE is "sanity": not starting the full run. Set MODE = "full" in cell 1 and Save & Run All (Commit).')
elif not SANITY_OK:
    print("Sanity check did not pass: the full run is NOT started.")
else:
    RUN_RC = run_stream(base)       # idempotent: finished phases (incl. the sanity check just done) are skipped
    print("full run exit code:", RUN_RC, "(0 = all phases complete, 2 = stopped early: see reports/run_stopped.md)")
"""),
    ("code", """# ================= CELL 6: REPORTS AND OUTPUT FILES =================
for f in ("reports/experiment_report.md", "reports/run_stopped.md", "reports/sanity_report.md"):
    fp = os.path.join(ROOT, f)
    if os.path.exists(fp) and (f != "reports/sanity_report.md" or MODE != "full"):
        print("=" * 20, f, "=" * 20); print(open(fp).read())
total = 0
for dp, dn, fn in os.walk(ROOT):
    for x in fn: total += os.path.getsize(os.path.join(dp, x))
print(f"output folder {ROOT}: {total/1e9:.2f} GB (Kaggle keeps about 20 GB of /kaggle/working)")
for d in sorted(os.listdir(ROOT)):
    print("  ", d)
"""),
]


def build() -> dict:
    cells = []
    for kind, text in CELLS:
        src = text.rstrip("\n").splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def as_script() -> str:
    """The code cells joined (for running the notebook without Jupyter in tests)."""
    return "\n\n".join("".join(c["source"]) for c in build()["cells"] if c["cell_type"] == "code")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "ycode_kaggle_run.ipynb")
    a = ap.parse_args()
    a.out.write_text(json.dumps(build(), indent=1))
    print("wrote", a.out)
