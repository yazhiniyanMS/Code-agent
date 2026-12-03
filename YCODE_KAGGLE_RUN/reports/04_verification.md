# 4. What was verified, and what was not

## Verified here (CPU only, tiny random model, 2026-11-30)

Command (from `YCODE_KAGGLE_RUN/`): `/home/user/venv311/bin/python -m pytest tests -q -p no:cacheprovider -rA`
(the `ycode` package taken from a clean checkout of `origin/main` 0e3a797). Result: **44 passed, 0 failed, exit 0**
(`logs/local_test_run.log`). Covered:

* Unit (34): stability guard (NaN, spike, gradient explosion, vanishing, validation degradation, early stopping), hardware planner
  (no GPU, 2xT4, 16 GB no-bf16, 80 GB bf16; estimates never exceed 92% of memory; Lion never planned with fp16), the 49-item suite
  (every reference passes its tests; every stub or buggy version fails; source-constraint tests cannot be cheated), deterministic splits,
  alpha-equivalence, suite-leak detection, external-data refusal and filtering, verdict rule, secret scrubbing, atomic JSON.
* Integration (10): full phase sequence with sanity check, slots, early stop, comparison; restart in a "new container" (work directory wiped)
  continuing from a verified slot; a non-finite learning rate stops the round, keeps the verified checkpoint, and retries are bounded;
  a byte-flipped `latest` is detected and `best` is used instead; a failed slot replacement leaves the old slot intact; periodic pruning order;
  wall-clock stop before the reserve; continued pretraining (licence-tagged corpus, held-out package, decontamination, best-bpb slot,
  hand-over to SFT) and its "did not beat baseline, so not used" branch.

## Bugs the tests found and I fixed

1. Background data prefetch ran in a thread; the repository's generators use `SIGALRM`, which only works in a main thread. It would have
   crashed round 1. Prefetch is now a separate process.
2. The slot verification ran a bf16 forward without autocast (dtype error). Fixed.
3. The throughput check was called with a wrong argument form. Fixed.
4. The planner's activation estimate double-counted layers, which hid the v4 fallback. Fixed.
5. A test scenario (learning rate 1e9) did not actually diverge on the tiny model, so the test was wrong, not the guard; it now uses a NaN learning rate.

## Measured findings about the data (not about training)

* 156 of 4,380 generated production examples (3.6%) equalled or computed a suite reference solution; they are now filtered out.
* 230 raw examples per round match some held-out reference up to renaming; the repository exempts reviewed shared building blocks and removed none
  at seed 2001, and my suite filter removes only suite matches. Whether those exempt matches matter for dev/bench is inherited from earlier work, not re-judged here.
* 11 of 1,610 pretraining files in a 12 MB sample contained a function equal to a held-out reference and are dropped.

## NOT verified (nothing below was run)

* Any GPU execution: CUDA, fp16 loss scaling, FSDP + Muon, Lion on a GPU, multi-GPU launch via `torch.distributed.run`, GPU monitoring via nvidia-smi.
* Speed, memory, tokens/s of any kind; the 8.5-hour budget behaviour with real round times.
* The notebook on Kaggle (paths of attached datasets, `/kaggle/temp`, output size limits, session limits, quota).
* Any baseline or trained score from a GPU; any claim that training improves YCode.
* Behaviour on a 1.5B checkpoint (tests used a 0.6M-parameter model); checkpoint export/verify time at 1.5B is unmeasured.

## Addendum 2026-12-01: the notebook in a simulated fresh Kaggle (CPU, tiny random model)

Setup: a fake `/kaggle/input` (the generated `ycode-code.zip`, and a tiny model in a dataset folder), empty `/kaggle/working` and `/kaggle/temp`; the
notebook's code cells run as one script (`make_notebook.as_script()`), `MODE` set to each value in turn, with `YCODE_ALLOW_CPU=1`,
`YCODE_EXPECT_SHARDS=0`, `YCODE_EXTRA_ARGS=--smoke` (tiny CPU candidate, few steps, the REAL evaluator on 3 items per set).

* `MODE="sanity"`: found and unzipped the code, found the model, all 9 checks ok, printed SANITY PASSED, did not start training.
* `MODE="full"`: sanity -> data and manifests -> corpus (real licence audit, decontamination, held-out package) -> baseline (real `ycode-lm eval`,
  suite, held-out loss, bits per byte, inference speed) -> continued pretraining round -> hand-over to SFT -> two SFT rounds with selection ->
  final evaluation -> comparison -> export load-test of `best` and `latest` through `LocalLM` -> report -> checksums; **exit 0**;
  `evaluation/source_unchanged.json: unchanged = true`.
* Failure path (no GPU, no candidate possible): ended cleanly with `SANITY FAILED`, printed the report, **did not** start the full run.
* Bundle builder on the real v5: `ycode-code.zip` 0.41 MB; `ycode-lm-v5/` 3.05 GB in 107 files (103 shards + `model.pt` + `info.json` +
  `README.md` + metadata), hard-linked (no extra disk), `model.pt` sha256 equals the recorded `68fe1ce8...`.
* Dependency check: importing the harness and `ycode.lm` loads only `torch`, `numpy` and torch's own dependencies; no `pip install` is needed.
* Final suite on the final code: **36 passed, 0 failed** (`logs/local_test_run.log`).

Bugs found by this simulation and fixed: the report omitted the pretraining outcome; a sanity failure with no candidate wrote no report;
T4-class GPUs were reported as bf16-capable (torch counts emulation; the repository's own test is compute capability >= 8, now used).

Still NOT verified: everything listed above under "NOT verified" (any GPU, FSDP/fp16/Lion on CUDA, real speeds and memory, the real Kaggle
mount paths and limits, a 1.5B checkpoint's save/export/verify time).
