# Kaggle execution guide: copy and paste, in order

Nothing here has run on a real GPU. What *was* run: the whole notebook flow in a simulated fresh Kaggle tree (`/kaggle/input`,
`/kaggle/working`, `/kaggle/temp`) on CPU with a tiny random model, plus 36 automated tests (see `reports/04_verification.md`).
Anything about Kaggle itself below is from my memory of the product and from third-party pages I could not confirm against Kaggle's
own documentation; those items are marked **(check)**. If a menu label differs, pick the closest one.

## 0. Get the harness onto your computer

The `YCODE_KAGGLE_RUN/` folder only exists in the cloud session (it is uncommitted by design). Download `YCODE_KAGGLE_RUN.zip` (sent to you with the
final message of the session). Then, on your computer (needs `git` and Python 3.10+; **no GPU, torch or internet-only
packages are needed for the bundle step**):

```bash
git clone https://github.com/yazhiniyanMS/Code-agent.git      # skip if you already have a clean checkout of main
cd Code-agent
git log -1 --format=%h                                         # e.g. 0e3a797 or newer; the zip was tested against 0e3a797
unzip ~/Downloads/YCODE_KAGGLE_RUN.zip -d .                    # creates ./YCODE_KAGGLE_RUN
ls models/ycode-lm-v5 | wc -l                                  # must print 106: model.pt, info.json, README.md and 103 shards
```
If it prints less, run `git pull` and check again. The bundle script refuses to run unless `model.pt` and exactly 103 shards are present.

## 1. Generate both dataset bundles (replace YOUR_KAGGLE_USERNAME)

```bash
cd YCODE_KAGGLE_RUN
python3 scripts/make_bundle.py --repo .. --user YOUR_KAGGLE_USERNAME --out kaggle_datasets
```
Expected tail of the output:
```
ycode-code/ycode-code.zip: 0.41 MB, sha256 ...
ycode-lm-v5/: 3.05 GB in 107 files (model.pt sha256 68fe1ce80b6d029976746600a6f8c5594941aa5cda35e67d8c60a24e52230272)
```
(`68fe1ce8...` is the recorded hash of v5's `model.pt`; if yours differs, stop: it is not the shipped v5.) The model files are
**hard-linked or copied; `models/ycode-lm-v5` is never modified.** Result:

| Folder | Contents | Size (measured here) |
| --- | --- | --- |
| `kaggle_datasets/ycode-code/` | `ycode-code.zip`, `dataset-metadata.json` | 0.41 MB |
| `kaggle_datasets/ycode-lm-v5/` | `model.pt`, 103 `model-*-of-00103.pt`, `info.json`, `README.md`, `dataset-metadata.json` (all at top level) | 3.05 GB, 107 files |

Also upload nothing else: not `models/ycode-lm-v2..v4`, not any checkpoint, no token.

## 2. Upload the datasets to Kaggle

**Option A: website (no CLI, no token).** kaggle.com -> Datasets -> **New Dataset** -> drag the contents of
`kaggle_datasets/ycode-code/` (the zip; the metadata file is optional here) -> Title `ycode-code` -> **Private** -> Create. Repeat with
the contents of `kaggle_datasets/ycode-lm-v5/` (all 107 files) -> Title `ycode-lm-v5` -> Private -> Create. Wait until both show "Ready".
A zip that Kaggle extracts or keeps as a zip are both handled by the notebook.

**Option B: CLI.** Create your own API token on Kaggle (Settings -> API) and install it as Kaggle's documentation says **(check)**; I never
see or handle it.
```bash
pip install kaggle
kaggle datasets create -p kaggle_datasets/ycode-code
kaggle datasets create -p kaggle_datasets/ycode-lm-v5
kaggle datasets status YOUR_KAGGLE_USERNAME/ycode-code
kaggle datasets status YOUR_KAGGLE_USERNAME/ycode-lm-v5          # both must say: ready
```
(These create **private** datasets; do not add `--public`.)

## 3. Create the notebook and set it up

1. kaggle.com -> **Code** -> **New Notebook**.
2. **File -> Import Notebook** -> choose `YCODE_KAGGLE_RUN/ycode_kaggle_run.ipynb`.
3. Right sidebar **Input -> Add Input -> Your Datasets**: add `ycode-code` and `ycode-lm-v5`.
4. **Session options / Settings** (menu labels vary):
   * **Accelerator: GPU T4 x2** if offered. This is my first choice because two 15 GB GPUs are the only way v5 trains fully; the
     FSDP path it uses has *no recorded GPU run in this repository* and is exactly what the sanity check tests. If it is not
     offered, pick **GPU P100** (the pipeline then trains the top blocks only). Whatever you pick, the sanity report states what
     ran. P100 availability **(check)**: one third-party page says it was retired.
   * **Internet: Off** is fine (nothing is downloaded).
   * **Persistence:** files only / default; nothing special is needed.
   * Language: Python.
5. Do not add a Secrets entry. The notebook uses no token.

## 4. FIRST CELL TO RUN, and what success looks like

Run **cell 1** first (it is the "SETTINGS + ENVIRONMENT DIAGNOSTICS" cell, `MODE = "sanity"`). It prints, with no dataset needed:
Python, `nvidia-smi`, torch/CUDA, each GPU's name, memory, compute capability and **native bf16 yes/no**, RAM, free disk, and the
attached inputs. Check: `GPU_OK = True` and the GPU names are what you chose.

Then run cells 2-6 (or **Run All**; with `MODE = "sanity"` nothing long can start). Expected in the output:
* cell 2: `FILES_OK = True` and a line `model files: 103 shards + model.pt`;
* cell 4 ends with **`==========  SANITY PASSED ==========`**, preceded by a table where every check is `ok`:
  `model_loads, dataset_and_batch_shapes_dtypes, training_runs, loss_finite, gradients_finite_and_flowing, optimizer_updates_weights,
  validation_runs, checkpoint_saves_and_loads, resume_continues`, and a line
  `MEASURED: <tokens/s> tokens/s, <s> s/step, peak GPU memory <MB> MB, mean GPU utilization <%>`.
* **Sanity succeeded** only if all of the above hold. If you see **`SANITY FAILED`**, read the printed table: the line under it says
  what to do for each failed check. The run is **not** started. If the first candidate fails (for example out of memory) the pipeline
  tries the next smaller one by itself; only if **all** fail does it stop. Send me `reports/sanity_report.md` and the `logs/sanity_logs/` folder
  (both appear in the notebook output) and I will fix it.

Time and quota: the sanity check loads the 1.5B model a few times; expect minutes to a quarter of an hour **(unmeasured)**. It uses your GPU quota.

## 5. Start the full training run

Only after SANITY PASSED: in cell 1 change
```python
MODE = "full"
HOURS = 8.0      # must be LESS than your session limit. Third-party pages disagree (9 h vs 12 h); 8.0 is safe for either. (check)
```
then **Save Version -> Save & Run All (Commit)**; in the dialog choose the same GPU accelerator. The notebook repeats the sanity check
(a new session keeps nothing), and starts the long run only if it passes. You may close the browser.
Weekly GPU quota is reported as about 30 hours **(check)**; a full run uses about `HOURS`. If your remaining quota is smaller than `HOURS`,
lower `HOURS`.

What the full run does and records is in `reports/03_training_plan.md`. It will never start a round that would eat into the reserve
(`RESERVE_MIN = 75`) kept for the final evaluation, and it stops early on its own rules (instability, no improvement).

## 6. If Kaggle disconnects or the session ends

* A Commit run keeps going in the background if only your browser disconnects.
* If the **session itself** ends (time limit, crash): open the notebook's **Versions** list, open that version -> **Output**. The files under
  `YCODE_KAGGLE_RUN/` (state, `checkpoints/latest`, `best`, `pretrain_best`, logs) are the saved output **(check: Kaggle may not keep the
  output of a version that errored; the notebook is written to end cleanly instead of raising)**.
* To continue: **Output -> New Dataset** (name it `ycode-run-state`), attach it as an input to the notebook, keep `MODE = "full"`, Save & Run All.
  Cell 3 copies the saved state back (without `periodic/` checkpoints), and the run continues from the newest checkpoint that **verifies by
  loading**; at most one round (about 20-25 min of work) is repeated, and the wall-clock budget counts the hours already used.
* The v5 original is never written (it is a read-only input); at the end the run re-hashes it and records `evaluation/source_unchanged.json`.

## 7. Download the result

1. Notebook -> **Versions** -> the finished version -> **Output** tab -> **Download All** (or download single folders).
   CLI: `kaggle kernels output YOUR_KAGGLE_USERNAME/YOUR-NOTEBOOK-SLUG -p ./kaggle_output`.
2. The part that matters: `YCODE_KAGGLE_RUN/checkpoints/best/` (bf16 shards, loadable by `ycode --local` / `LocalLM`),
   `evaluation/comparison.json`, `reports/experiment_report.md`, `logs/` (`training_log.csv`, `rounds.csv`, `gpu_log.csv`).
3. Size: Kaggle keeps about 20 GB of `/kaggle/working` **(check)**; the harness keeps the footprint under 17 GB (it prunes `periodic/` first) and
   never writes large AdamW optimizer state into the output.
4. **Read `reports/experiment_report.md` first.** Its verdict (IMPROVED / WORSE / INCONCLUSIVE) comes from a rule fixed in advance. It labels every
   number MEASURED or ESTIMATE. Then re-run the evaluation yourself on the downloaded `best`:
   ```bash
   python3 YCODE_KAGGLE_RUN/scripts/evaluate.py --model kaggle_output/YCODE_KAGGLE_RUN/checkpoints/best --out my_eval --device cpu
   ```
   (CPU evaluation of a 1.5B model is slow: about 14 s per problem in the recorded CPU baseline, so a few hours for all sets.)

## 8. Expected GPU runtime: what I can and cannot say

**I have no GPU measurement.** Any number I gave you would be a guess. What exists: the sanity report prints the *measured* tokens/s and
seconds per step of your actual GPU on your actual configuration, and the full run's `logs/rounds.csv` records every round's time. Rough
reasoning only: a 1.5B model needs about 9 GFLOPs per training token (6 x parameters); at a T4's few-tens-of-percent utilization that suggests
**on the order of 1-2k tokens/s per GPU (ESTIMATE, unverified)**, i.e. tens of millions of tokens in 8 hours. Judge by the measured figure in
your sanity report, not by this sentence.

## 9. Things that could still bite you (known, unverified)

* The FSDP + Muon + fp16 path on 2 x T4 has never run on a GPU in this repository. The sanity check is the test; if it fails the pipeline falls back.
* Kaggle's current torch version is unknown to me; the harness was developed against torch 2.14 and uses features from torch >= 2.4 (cell 1 warns if older).
* The Kaggle image's installed packages decide the size of the pretraining corpus; the run reports what it found (`dataset/pretrain_manifest.json`).
* Third-party pages disagree on Kaggle's session limit (9 h or 12 h), P100 availability and output file-count limits. Check your own account page.
