# 2. Dataset audit

**[M]** = measured in this container on 2026-11-30; **[V]** = read from code or a recorded file; **[U]** = decided at run time on Kaggle.
No dataset is downloaded by this pipeline, and no dataset from the internet was inspected: this container reaches neither Kaggle
nor any dataset host (the network policy returns 403). Kaggle-hosted datasets were therefore **not** assessed (see 2.4).

## 2.1 Table

| Dataset | Source | Samples | Format | Quality | Licence | Usage |
| --- | --- | ---: | --- | --- | --- | --- |
| **Production SFT mix** (basics write/bug-fix, compositions, contrast pairs, novel) | The repository's own generators, `ycode.lm.rounddata` (seed `2000 + round`) | 4,380 generated per round, **4,224 kept** after the suite filter [M, seed 2001]; fresh seeds each round | chat prompt + code answer, answer-only loss | synthetic, templated, answers executed/validated; narrow families (the reason transfer is poor, section 1.4 of the audit) | MIT (repository `LICENSE`) | SFT main run; arm `production` |
| **Diverse SFT mix** (adds the idiom curriculum: verified programs in several phrasings, bug-fix and contrast variants) | same, options `idioms_*` | 6,632 generated [M, seed 2001] (2,252 curriculum); about 80 s to build | same | synthetic; every curriculum answer is checked to compute its program on its inputs | MIT | SFT pilot arm `diverse` (chosen only if it wins the pilot) |
| **Validation set** | same generator, seed 9001 (never a training seed) | about 4.2k | same | in-distribution (template families): a *loss* signal, **not** a generalization measure | MIT | held-out answer loss, identical batches for baseline and trained model |
| **Python standard library** | the Python installed in the Kaggle image | [U] (12 MB sample: 1,610 files [M]) | `.py` text; plus docstring-to-code instruction examples (4,804 per 12 MB [M]) | real, reviewed code | PSF-2.0 | continued pretraining; `test` packages excluded |
| **Installed permissive packages** | `site-packages` of the Kaggle image | [U] | `.py` text | real code, varied quality | the package's declared licence (read from its metadata); only MIT/BSD/Apache/PSF/ISC/Unlicense/0BSD/CC0/zlib-class | continued pretraining |
| **Excluded packages** | same | [U] (here: 15 of 73 installed packages are `unknown`, 0 copyleft [M]) | | | copyleft (GPL family, MPL, CC-BY-SA, NC) or **no declared licence** | not used; listed in `dataset/license_audit.json` |
| **Held-out packages** | 6 permissive packages chosen by a hash of their name | [U] | `.py` | | as above | **evaluation only**: bits per byte on code never trained on; excluded from the corpus |
| **Evaluation sets**: bench 65, dev 62, unseen-v1 53, suite-v1 49 (unseen-v2 sealed) | code-defined, fingerprinted (`evalsets.manifest()`, `suite_v1.manifest()`) | 229 | prompt + unit tests | executable tests | MIT | **never trained on**; selection uses dev (clean view) + unseen-v1 only |
| Original replay rows (200 per round in earlier runs) | a stdlib SFT set that was **not preserved** [V] | lost | | | | not used (`replay: 0`); the loss is documented, not hidden |
| **Attached Kaggle datasets** | none assessed | 0 | | | | optional: `--external` admits a dataset only after the checks in 2.3 |

## 2.2 Leakage and contamination checks, and what they found

1. **Evaluation text never enters training.** Data seeds are disjoint from the validation seed (asserted in `split_manifest.json`);
   evaluation sets are code-defined.
2. **Held-out equivalents are removed from SFT data.** The repository's own check (`datacheck.find_held_out_equivalents`: skeleton plus
   probe-based behavioural equivalence) runs on every round, and `suite_filter()` adds the same check against the suite.
   **Finding [M]:** before the suite filter, **156 of 4,380 production examples (3.6%)** and 271 of 6,632 diverse examples computed
   or equalled a suite reference solution (`initials`, `area_rectangle`, `safe_divide`, ...). The generators teach the same basic
   functions the suite asks for, so a naive suite would have been partly contaminated. Those answers are removed from training in
   every round, and the removal count is written into each round's manifest (`suite_filter_removed`). The repository's *own* held-out
   filter removed none at seed 2001 [M].
3. **Pretraining text is decontaminated for the first time.** Earlier pretraining text was never audited (flagged in `research/`).
   Every corpus file containing a short function that equals, up to renaming, a benchmark/dev/unseen/suite reference solution is dropped.
   **Finding [M]:** 11 of 1,610 files in a 12 MB sample were dropped (for example a `dict_size`-equal function in `pyparsing`, a `product`-equal
   one in `torch`). Limit: behaviourally equivalent but differently written functions in pretraining text are **not** detected.
4. **Deterministic splits.** Round seeds, validation seed, corpus shuffle seed (1337), the held-out package choice (name hash) and the
   in-run validation split (first 5% of each round) are all fixed. Manifests with file hashes: `dataset/dataset_manifest.json`,
   `dataset/split_manifest.json`, `dataset/pretrain_manifest.json` (written on Kaggle, with the corpus hashes).
5. **Train/validation overlap.** Validation (seed 9001) and training rounds come from the same templated generators, so exact
   (prompt, answer) overlap between them is expected. The validation loss is therefore labelled in-distribution; generalization is judged
   by unseen-v1, the suite, and bits per byte on held-out packages.

## 2.3 Attaching your own data

`--external specs.json` takes a list of `{name, path (jsonl), prompt_field, response_field, license (SPDX id), url, max_examples}`.
A source with a missing or non-permissive licence is **refused**; the rest passes through: length bounds, parse check of every code
block, exact-duplicate removal, same-code-as-an-evaluation-reference removal, 8-gram overlap >= 50% with any evaluation text, definition of
an evaluation item's name, and the behavioural-equivalence check. Every rejection is counted in the audit
(`dataset/dataset_manifest.json -> external`). Tested in `tests/test_units.py`.

## 2.4 What is not known

* Which Kaggle datasets would help, and their licences: not inspected (no access). Candidates should be reviewed by you for licence and
  provenance before being attached; I would not attach a dataset whose licence I cannot read.
* The size of the Kaggle image's corpus. `corpus.build_corpus` records it at run time.
* Whether 150-300 MB of installed-package code (about 40-90M tokens) moves a 1.5B model: that is the experiment, measured by bits per byte.
