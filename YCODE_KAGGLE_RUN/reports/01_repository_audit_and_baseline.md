# 1. Repository audit and baseline

Labels: **[V]** verified by reading the code or a recorded result in the repository; **[M]** measured in this container
today; **[E]** estimate; **[U]** not testable here (no GPU, no Kaggle access).

Source audited: `origin/main` at `0e3a797` (a clean checkout; nothing was modified). All work for this run lives in the new
directory `YCODE_KAGGLE_RUN/`; `models/`, existing scripts and existing experiment records are untouched.

## 1.1 The model **[V]**

| | v2 | v3 | v4 | **v5 (shipped, the strongest intact model)** |
| --- | ---: | ---: | ---: | ---: |
| Parameters | 7,738,112 | 40,844,416 | 100,047,616 | **1,523,202,304** |
| Layers x width | 8 x 256 | 13 x 512 | 34 x 512 | **34 x 2048** |
| Query / KV heads | 8 / 2 | 8 / 2 | 8 / 2 | **32 / 8** (grouped-query attention) |
| Context | 512 | 1024 | 1024 | **1024** |
| Vocabulary | 8192 (byte-level BPE, shared by v2-v5; `tokenizer.json` sha256 prefix `7079ff7b`) | | | |

Common to all: decoder-only GPT; **RMSNorm** (eps 1e-6, computed in fp32); **RoPE** (base 10,000); **QK-norm**; **SwiGLU**
MLP (hidden `64*ceil(int(8d/3)/64)`); tied embedding and output head; no biases; dropout 0; attention through
`F.scaled_dot_product_attention` (causal, KV repeated for GQA). Initialization: N(0, 0.02) for linear and embedding weights,
residual projections (`proj`, `down`) scaled by `0.02/sqrt(2*n_layer)`. Checkpoint format `ycode-lm`: a dict with
`config`, `model`, `tokenizer`, `step`, `stage`, `val_loss`; large models export as bf16 shards (v5: 103 shards) with an index in
`model.pt`; optimizer state is a separate `optim.pt`; the data sampler position is `sampler.json`.

## 1.2 How it is trained **[V]**

* Objective: next-token cross-entropy. Pretraining: random windows of packed code. SFT: chat-formatted examples, **loss on answer
  tokens only** (mask weights; up-weighted tokens where an answer differs from a neighbouring task's code).
* Optimizers (`ycode/lm/optim.py`): AdamW, Muon (hidden matrices; AdamW for the rest), **Lion** (one bf16 state per weight, applied
  *during backward*, so full gradients never exist: how v5 trained in 15 GB). Lion needs `grad_accum 1`, one process, no fp16.
* Schedule: warmup, then warmup-stable-decay (`decay_frac 0.2`, cosine to `min_lr`), or cosine. Gradient clip 1.0, weight decay 0.1.
* Precision (`ycode/lm/precision.py`): an explicit request runs as asked or raises; `auto` picks bf16 on GPUs with bf16 units and
  fp16 otherwise (fp16 uses dynamic loss scaling, counted skipped steps). FSDP sharding (`--shard`) for models that do not fit one GPU.
* Safety already in the trainer: batch shape/vocabulary checks, a non-finite-loss check **before** backward, non-finite-gradient stop,
  atomic checkpoint write (tmp + rename), SHA-256 in `info.json`, resume with optimizer and data position.
* Missing, and added by this run's harness: best/latest/periodic slot management, rollback and learning-rate back-off after an
  unstable round, a wall-clock budget, RNG/sampler continuity across sessions through deterministic per-round seeds.
* There is **no GPU-specific code** beyond device selection, autocast, FSDP and `fused` AdamW. The CPU fallback is the same code path **[V]**.

## 1.3 What was trained, and how well **[V]** (recorded results)

v5 was grown from v4 (width x4, function-preserving) and then trained for **600 steps x 4,096 tokens = about 2.5M tokens** of
continued pretraining plus **60 packed steps** of instruction tuning (`models/ycode-lm-v5/README.md`). That is a tiny budget for 1.5B
parameters.

Evaluation sets (`ycode.lm.evalsets`, version `eval-v5.1-1`): **bench** 65 (30 standard + 20 fresh write problems, 15 bug fixes; reported,
never used to choose), **dev** 62 (47 write + 15 bug fix, one word away from trained concepts; used to choose; 44 *clean* items),
**unseen-v1** 53 (concepts no generator produces), **unseen-v2** (sealed; not used by this run).

| Model (greedy decoding) | dev /62 (clean /44) | unseen-v1 /53 | bench /65 | source |
| --- | ---: | ---: | ---: | --- |
| v5 shipped (the baseline of this run) | 3 (3) | 0 | 4 | `experiments/baselines/v5_2026-11-06` (CPU, reproduces the published 0/30 + 4/15) |
| v5 round 54 (checkpoint **lost**) | 39 (27) | 2 | 22 | `experiments/v51/MISSION_REPORT.md` |
| v4 untuned / fine-tuned 12 rounds (CPU, 2026-11-27) | 3 -> 37 (24) | 0 -> 2 | 6 -> 23 | outside the repository (`/home/user/runs/RESULTS.md`) |

## 1.4 Why earlier runs did not produce a model that generalizes **[V]** unless marked

1. **Fine-tuning moves dev, not transfer.** Across rounds 8-56 and every later variant (V6-V13), dev rose from 3 to about 39 and
   unseen-v1 from 0 to 2-5. The same ceiling appears at 100M and at 1.5B parameters (v4: 37 / 2). Model size was not the limit.
2. **Half of all lost points is copying a memorized neighbour** (`ERROR_ANALYSIS.md`): the model writes the body of the most similar
   training function and ignores the word that differs (`to_upper` -> `to_lower`'s body). Another quarter is reasoning.
3. **Cross-family transfer never appeared** (V8, V9: held-out families 1-2 of 66). Training a new family alone **erased** an earlier one
   (V10 R2). So more rounds of the same template data are not the lever.
4. **The pretraining is very small** (2.5M tokens, above) and was never audited for contamination; the instruction data comes from
   template generators. Both facts point at the base model's knowledge as the open lever, which only a GPU session can move.
5. **Evidence quality.** The dev set was partly contaminated (the study in `research/`: 18 of 62 dev slots computed by training functions;
   removing them changes the pass rate by +1.5 points, interval -8.6 to +11.0). That is why selection here uses the *clean* dev view.
6. **Process failures.** The container holding every checkpoint after round 54 was lost; nothing was durable. Hence atomic, verified
   checkpoint slots written to Kaggle's persistent output and a resumable state file.

## 1.5 Baseline procedure for this run

The first thing the Kaggle pipeline does (before any training) is evaluate the shipped v5 with the **same harness it will use for the
trained model**: the repository's `ycode-lm eval` for bench / dev / unseen-v1 (official, clean, robust views), the A-G suite (49 items),
syntax-valid rate, held-out answer loss, held-out bits per byte, inference speed and peak memory. Results go to
`evaluation/baseline_results.json`. The recorded CPU numbers above are the cross-check: greedy decoding should reproduce them closely
(GPU kernels can flip a rare token, so a one-or-two-item difference would not be a bug; a larger one would be reported).
**No baseline number in this report was produced on a GPU.**
