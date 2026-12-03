# YCode-LM overnight run for Kaggle: ready to launch, **not yet launched**

**Start with `KAGGLE_GUIDE.md`** (copy-paste commands for bundling, uploading, notebook settings, sanity check, full run, recovery,
download). Nothing here has trained a model: the authoring environment has no GPU and cannot reach Kaggle. What was run is the
complete notebook flow in a simulated fresh Kaggle tree on CPU with a tiny random model, plus the automated tests
(`reports/04_verification.md`, `logs/local_test_run.log`). There is **no claim of improvement**.

```
YCODE_KAGGLE_RUN/
  KAGGLE_GUIDE.md                 the execution guide
  ycode_kaggle_run.ipynb          the notebook (7 cells: settings+diagnostics, find files, restore, SANITY, full run, reports)
  scripts/
    make_bundle.py                builds the two Kaggle datasets (ycode-code.zip; flat ycode-lm-v5 folder) + BUNDLE_REPORT.txt
    train.py                      the pipeline (--sanity-only for the short check; idempotent: run again to resume)
    resume.py  evaluate.py  make_notebook.py
    ycode_kaggle/                 orchestrator, ckpt (slots), guard, plan, corpus, data, evals, suite_v1, sanity, diagnostics, report, package
  reports/                        01 audit+baseline, 02 dataset audit, 03 training plan, 04 verification, experiment_report.md (pre-run placeholder)
  dataset/                        dataset_manifest.json, split_manifest.json (pre-computed; the Kaggle run adds pretrain_manifest.json, license_audit.json)
  tests/                          26 unit + 10 CPU integration tests
  logs/local_test_run.log         the last full test run
```

Design in one paragraph: sanity gate first (nothing long starts if any check fails; a failed check writes `reports/sanity_report.md`
with per-check advice) -> baseline of the shipped v5 under the same harness -> continued pretraining on licence-audited, decontaminated
installed Python code (kept only if it lowers held-out bits per byte) -> instruction-tuning rounds with pilots and early stopping on
dev(clean)+unseen-v1 -> final evaluation of `best` -> verdict by a rule fixed in advance. Verified atomic checkpoint slots, rollback on
instability, wall-clock cutoff with a reserve, resume from the last verified checkpoint, original v5 re-hashed at the end.
