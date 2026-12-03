# Recovery record, 2026-12-03

On 2026-12-03 the cloud container that held this folder was replaced. Nothing in it had been committed (by the author's
instruction at the time), so the folder, every training artifact and several other work products were lost. This file records
exactly what was recovered, how, and what is gone. Nothing below is inferred from memory.

## Source used

The only surviving source was the Claude Code session transcript of the session that wrote the folder
(`~/.claude/projects/-home-user-Code-agent/<session>.jsonl`, 1,303 records, 2026-11-27 05:01 to 2026-12-03 01:12 UTC). It contains
every file-writing tool call with its exact content. `scripts/recover_from_transcript.py` replays, in their original order:

* 33 `Write` calls (full file contents);
* 30 Python patch steps (`p='...'; s=open(p).read(); s=s.replace(...); open(p,'w').write(s)`), 3 `cat >`/`cat >>` heredocs and
  5 `sed -i` edits, each run in the directory it originally ran in (relative targets resolved against the folder layout);
* commands the transcript shows as denied are skipped (they never ran); no other command is executed.

No `YCODE_KAGGLE_RUN.zip`, durable mirror copy or remote branch with this content existed in the new container or on GitHub.

### Evidence that the replay is exact

* `grep -n` output recorded in the transcript right after the last orchestrator patch lists `_prior` on lines 86, 92, 113, 114, 121
  and 173 of `orchestrator.py`; the replayed file has them on exactly those lines.
* `maybe_benchmark` occurs 3 times (the transcript's `grep -c` printed 3); the per-round disk guard (`min_free_gb_round`), hourly
  periodic checkpoints (`maybe_periodic`), fresh-machine resume (`ensure_work_inputs`) and the crash-safe clock are all present.
* All 32 Python files parse; the test suite passes (see below).

## Recovered (exact, from the transcript)

The whole harness: `scripts/ycode_kaggle/*` (orchestrator, ckpt, guard, plan, corpus, data, evals, suite_v1, sanity, trainer,
diagnostics, report, package, common), `scripts/train.py`, `resume.py`, `evaluate.py`, `make_bundle.py`, `make_notebook.py`,
`durable_mirror.py`, `tests/` (units, pipeline, helpers, conftest), `README.md`, `KAGGLE_GUIDE.md`, `reports/01-04`,
`reports/experiment_report.md`. This includes every improvement made after the zip that was sent on 2026-12-01: hourly checkpoints,
the 12-hour benchmark, resume on a fresh machine, the crash-safe elapsed-time clock, and `durable_mirror.py`. Atomic slot writes,
hash-and-load verification, the disk-space floor, recovery from the newest verified slot and progress/failure logging were part of
the harness from the start and are recovered with it.

## Regenerated (deterministic outputs, rebuilt by their scripts)

* `ycode_kaggle_run.ipynb` from `scripts/make_notebook.py`.
* `logs/local_test_run.log` by re-running the tests in this container.
* `dataset/dataset_manifest.json`, `dataset/split_manifest.json` from the generators (`data.dataset_manifest`, `data.split_manifest`).

## Changed during recovery (new, not in the transcript)

* `tests/conftest.py`, `tests/helpers.py`: the repository root is found relative to this folder, and the test tokenizer is
  extracted from `models/ycode-lm-v4/model.pt` (the lost container had them at `/home/user/wt-research` and `/home/user/runs`).
* `tests/test_recovery.py` (7 tests): durable mirror copy / floor refusal / corrupt-slot refusal / restore, hourly checkpoints,
  12-hour benchmark, crash-safe clock, fresh-machine rebuild of scratch inputs. These features had no tests before.
* `orchestrator.py`: a v4 candidate now trains the starting model when that model is itself a v4 (found by the recovery sanity check:
  the candidate was skipped unless `--v4-model` was given).
* `config/cpu_v4_restart.json`: the CPU run's configuration (as last set on 2026-12-02), with the start model changed to the shipped
  `models/ycode-lm-v4`, because the fine-tuned starting model was lost.
* `scripts/recover_from_transcript.py`, this file, `.gitignore` (keeps checkpoints, run state and bundles out of git).
* The branch `claude/affectionate-rubin-7rl1am` was fast-forwarded from `cba7ecc` to `origin/main` (`0e3a797`) before committing: the
  harness was built and tested against main and needs modules (e.g. `ycode/lm/precision.py`) that `cba7ecc` does not have. No history
  was rewritten.

## Permanently lost

* Every checkpoint of the CPU training run (6 continued-pretraining rounds on v4, step 1,410, best held-out bits per byte 0.711 vs
  1.082 for its starting model; no instruction-tuning round had run, so no coding score after training existed).
* `v4_finetuned_bf16`, the fine-tuned v4 that run started from (dev 37/62, unseen-v1 2/53, bench 23/65), and the 12 rounds of answers,
  scores and logs that produced it (`/home/user/runs`).
* The contamination study worktree (`wt-research/research`, `paper/`: audit code, results, figures, manuscript, PDF, reviews).
  It predates the surviving transcript (it was written on 2026-11-25) and was never pushed.
* The ternary YCode-10B design (`wt-ternary`: `YCODE_TERNARY_RESEARCH.md`, `ycode/lm/ternary/`, its tests and experiments): never
  pushed, predates the transcript.
* The uncommitted desktop-workspace changes on `claude/unified-workspace`: never pushed (no such remote branch), not in the transcript.

The author's own manuscript draft of 17 Nov 2026 is in the author's Google Drive and was never part of the lost data.

## Verification in the new container (2026-12-03)

Environment: Python 3.13.18, torch 2.15.0 (PyPI wheel; the PyTorch CPU index is blocked here), 4 CPU cores, no GPU.

| Check | Result |
| --- | --- |
| Harness tests (`pytest YCODE_KAGGLE_RUN/tests`) on the committed code | **43 passed, 0 failed** (26 unit, 10 pipeline integration, 7 recovery); `logs/local_test_run.log` |
| Repository tests (`pytest tests`) | **481 passed, 1 failed, 2 skipped** (27 min). Skips: no `huggingface_hub`, no CUDA. The failure, `test_assist.py::test_docs_answers_for_builtins_stdlib_and_keywords`, expects Python 3.11's `zip` docstring ("Yield tuples"); Python 3.13's reads "The zip object yields n-length tuples". Nothing under `ycode/` or `tests/` was changed. |
| End-to-end smoke (`train.py --smoke`: tiny CPU model, real evaluator on 3 items per set) | all phases complete, exit 0; export load-test of `best` and `latest` passed; source model unchanged |
| Sanity check on the shipped `models/ycode-lm-v4` (`train.py --sanity-only --config config/cpu_v4_restart.json`) | **PASSED**, all 10 checks, incl. checkpoint save + verify-by-loading and resume to the exact step (16); loss 1.241 -> 0.696 over 12 steps. Measured 184 tokens/s while two test suites shared the 4 cores (612 tokens/s was measured alone on the old container) |
| Tokenizer | `models/ycode-lm-v4` and `models/ycode-lm-v5` both embed the recorded tokenizer (sha256 `7079ff7b`, 8,192 tokens) |
| Bundle builder on the shipped v5 | 107 files, 3.05 GB; `model.pt` sha256 `68fe1ce8...` equals the recorded shipped v5 |
| Notebook | regenerated, 7 cells, all code cells parse |

No training run was started in the new container: a clean restart needs a machine that stays up (this environment has replaced its
container repeatedly). Start it with `scripts/train.py` and `config/cpu_v4_restart.json` (CPU) or the Kaggle notebook (GPU).
