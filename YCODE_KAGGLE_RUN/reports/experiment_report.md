# Experiment report: PRE-RUN PLACEHOLDER (no training has happened)

**Verdict: NOT EVALUATED.** This file exists so that no one mistakes the absence of results for a result. It is overwritten by
`scripts/train.py` at the end of a real Kaggle run (`ycode_kaggle/report.py` generates the real report from the run's own files).

| Required by the task | Status |
| --- | --- |
| Repository audit | done: `01_repository_audit_and_baseline.md` |
| Baseline measured under the run's harness | **not done** (needs the GPU session; the first thing the pipeline does). The recorded CPU baseline of v5 is quoted in the audit |
| Dataset audit, licences, leakage checks, deterministic split manifest | done: `02_dataset_audit.md`, `dataset/` (the Kaggle-image corpus audit is written on Kaggle) |
| Training pipeline, resume, checkpoint slots, stability guard | written and tested on CPU with a tiny random model: `04_verification.md` |
| Kaggle notebook and configuration | written; **never executed on Kaggle** |
| GPU training | **did not happen** (no Kaggle access from the authoring environment) |
| Trained checkpoint, training/validation logs of a real run | **none exist** |
| Baseline-vs-trained comparison | **none exists** |
| Did YCode improve? | **unknown** |

## Experiment

- Experiment ID: assigned at launch (`ycode-kaggle-<UTC date and time>`; stored in `state/run_state.json`).
- Architecture: YCode-LM v5, 34 x 2048, 1,523,202,304 parameters (unchanged).
- Planned method: continued pretraining on licence-audited installed Python code, then instruction tuning (`03_training_plan.md`).
- GPU, duration, tokens, throughput, losses: **none measured**.

## Benchmark comparison

| Metric | Baseline | New model | Change |
| --- | ---: | ---: | ---: |
| Validation loss | not measured | not trained | n/a |
| Syntax-valid rate | not measured | not trained | n/a |
| Test pass rate (dev clean + unseen-v1) | 3 + 0 = 3 /97 (recorded, CPU) | not trained | n/a |
| Python tasks | not measured on GPU | not trained | n/a |
| Debugging | not measured on GPU | not trained | n/a |
| Reasoning | not measured on GPU | not trained | n/a |
| Instruction following | not measured on GPU | not trained | n/a |

## Next experiment

Run the notebook (README, "What you do"), read the generated report, and re-run `scripts/evaluate.py` on the downloaded `best` yourself.
