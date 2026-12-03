# 3. Training strategy, configuration and experiment plan

Status of this plan: **designed, implemented and tested on CPU with a tiny random model. Not run on a GPU.** Every speed, memory and
quality statement about the GPU run is a design intention or an estimate (**[E]**), to be replaced by the measurements the pipeline
records. No result of the Kaggle run exists.

## 3.1 What the evidence says to do

| Evidence (audit, section 1.4) | Decision |
| --- | --- |
| v5 had only ~2.5M tokens of continued pretraining; 50+ rounds of template fine-tuning raised dev but never transfer (unseen-v1 2-5/53 at 100M and 1.5B) | Spend about half of the budget on **continued pretraining on real Python code** (the repository's existing `ycode-lm train` path and `prepare_dataset`), then instruction-tune. This is *continued pretraining*, a path the repository already supports, not a new method. |
| More of the same template data does not transfer; new families alone erase old ones (V10) | In the SFT stage, **pilot** the production mix against the richer `diverse` mix and keep the winner on the repository's primary metric (dev clean + unseen-v1). No new data format is invented. |
| The shipped training never audited its pretraining text | Licence filter + exact-function decontamination (`corpus.py`); held-out packages for an honest bits-per-byte measure. |
| All checkpoints after round 54 were lost with a container | Verified atomic slots, written to Kaggle's persistent output; resumable state file. |
| Dev is partly contaminated (research study) | Select on the **clean** dev view + unseen-v1; benchmark and suite are report-only. |

**Not used, on purpose:** LoRA/QLoRA (the trainer fine-tunes full weights, and the weak point is capacity-to-learn, not memory:
Lion/FSDP/partial-layer modes already fit memory), distillation (no teacher), architecture changes (v5's architecture stays, so existing
inference and evaluation work unchanged), new dependencies (none: the harness uses only what `ycode` already imports).

## 3.2 Feasibility **[E]** (replaced by measurement at run time)

The planner (`plan.py`) orders candidate configurations by hardware and *rules out* those whose estimated memory exceeds 92% of a GPU.
The sanity phase then runs real steps of each candidate in order until one passes; the winning candidate's measured seconds per step
fixes the round length. Estimated fits for the v5 (1.52B): fp32 master weights 6.1 GB, plus per-configuration state:

| Hardware | First candidate | Why | Main risk |
| --- | --- | --- | --- |
| >= 40 GB, bf16 (A100/H100 class) | full fine-tuning, AdamW, bf16 | everything fits | untested |
| 16-24 GB, bf16 (L4/A10/4090 class) | full fine-tuning, **Lion**, bf16 (the recipe that trained v5) | ~10 GB | untested on a GPU |
| 2 x 15-16 GB, no bf16 (**2 x T4**) | FSDP-sharded, **fp16**, Muon | no bf16 units; weights/gradients/optimizer sharded | **this path (FSDP + Muon + fp16) has no recorded GPU run in the repository** |
| 1 x 16 GB, no bf16 (P100) | AdamW on the **top 16/8/4 blocks only** | frozen blocks need no gradients/state | less capacity to change |
| anything | fallback: **v4 (100M)** | fits everywhere; far more tokens per hour | not the strongest model |

Throughput is unknown until measured. If a T4 delivers on the order of 1-2k tokens/s per GPU for a 1.5B model **[E]**, an 8-hour session
sees tens of millions of tokens: about 10x more than the CPU runs, still **tiny** next to normal pretraining. The expected effect of the
pretraining stage is therefore modest and uncertain; the held-out bits-per-byte measure will say whether it helps at all, and
`phase_pretrain` hands its checkpoint to SFT **only if it beat the baseline's bits per byte**.

## 3.3 Run structure and wall-clock budget (default 8.5 h; `--hours`)

1. Environment report (GPU, memory, CUDA, torch, RAM, disk, Python) -> `logs/environment.json`.
2. Data: validation set, manifests; pretraining corpus (about 10-20 min CPU **[E]**: 12 MB took 23 s here).
3. **Baseline**: the shipped v5 evaluated by the full harness -> `evaluation/baseline_results.json`. Its duration also sets the reserve.
4. **Sanity check** per candidate (12 steps): model loads; dataset and batch shapes/dtypes; loss finite; gradients finite and non-zero;
   optimizer changes weights; validation runs; checkpoint saves, verifies and loads; training **resumes** and reaches the right step;
   memory and GPU utilization recorded. Launch is refused if no candidate passes.
5. **Pretraining stage** (about 50% of the budget minus the reserve): pilot at two learning rates (half-length rounds from the baseline;
   lower held-out bits per byte wins), then rounds of ~25 min. Each round: train, **measure bits per byte before promoting**, promote and
   save only if healthy. Early stop when bits per byte has not improved by 0.003 for 2 rounds.
6. **SFT stage**: pilots (`production` vs `diverse`, then the winner at 0.4x learning rate), then rounds of ~15 min with fresh data
   (seed `2000 + round`). Every 3 rounds: evaluate the latest slot on dev + unseen-v1; keep `best` by *dev clean + unseen-v1*;
   early stop after 3 evaluations without a gain of >= 1 point.
7. **Reserve** (>= 75 min, and >= 1.3 x the baseline evaluation + 10 min): final evaluation of `best` on everything, comparison, export
   test, report, packaging. The loop refuses to start a round that would eat into the reserve.

Learning rates (starting points, then pilots): continued pretraining Lion 3e-5 (the project's own recipe for v5) / AdamW 1e-4 /
Muon 2e-4; SFT Lion 6e-5 (the recipe that took v4 from dev 3 to 37) / AdamW 2e-5 / Muon 2e-4. Schedule: warmup, stable, cosine decay
over the last 20% of each round; gradient clip 1.0; weight decay 0.1; context 1024; sequences packed. Effective batch: 4-8 sequences
x accumulation (set by the candidate); **[E]** about 16k tokens per optimizer step. These are the repository's defaults and the pilots'
inputs, not tuned values.

## 3.4 Stability, recovery and stopping

* **Per round** (`guard.py`): non-finite loss/gradient, loss spike (> 3x recent median and > 1.0 above), gradient explosion (> 20x median):
  fatal -> the round is discarded, **weights stay at the last verified checkpoint**, learning rate x0.5, at most 2 retries, then the run stops
  with the reason recorded. Out of memory: micro-batch halved, accumulation doubled (impossible with Lion: stops and says so).
  Vanishing gradients, low GPU utilization (< 30%), slow training: warnings in the log and report.
* **Validation**: held-out loss > 1.10 x best -> fatal; three consecutive rises -> overfitting warning. Pretraining: bits per byte > 1.03 x best -> fatal.
* **Early stopping** on the selection metric (SFT) and bits per byte (pretraining), not on epochs.
* **Checkpoints** (`ckpt.py`): `baseline` (a pointer with hashes; the source is never modified; set `copy_baseline` to copy), `latest`,
  `best`, `pretrain_best`, `periodic/step_N`. A slot is replaced only by a directory that was fully written and **verified by loading**
  (hash manifest, finite weights, finite forward pass); the old slot is deleted after the new one is in place; periodic checkpoints are pruned
  after a newer one verified; the footprint is kept under 17 GB (Kaggle output limit 20 GB). Tested, including a deliberately corrupted slot.
* **Resume**: `train.py` again, or `resume.py`. The state file records phase completion, rounds, global step, best metrics, retries and the
  elapsed wall-clock (a restart does not get a fresh budget). Restarts continue from the newest slot that verifies; at most one round is lost.

## 3.5 Evaluation and the decision rule (fixed in advance; `report.py`)

Same harness for baseline and trained model; greedy decoding; same device and precision. Reported: official, clean and robust scores on
bench/dev/unseen-v1; suite A-G pass counts; syntax-valid rate of every extracted answer; held-out answer loss; held-out bits per byte;
inference tokens/s and peak memory; per-item regressions and improvements.
**IMPROVED** only if the selection metric (dev clean + unseen-v1, /97) is up >= 3, the suite loses no passes, syntax validity does not fall
> 2 points, and held-out loss falls. **WORSE** if the selection metric falls. Otherwise **INCONCLUSIVE**: a gain under 3 points cannot be told from
noise with 62/53 items, one seed and one greedy decode. "Generalization improved" is a separate statement (unseen-v1 or suite up >= 3).

## 3.6 What this run cannot establish

One seed, no confidence interval on a single run, small sets, and a baseline decoded once. A real improvement would need repeating on another
seed. If the verdict is IMPROVED, the honest wording is "improved on these sets under this protocol", not "better at programming".
