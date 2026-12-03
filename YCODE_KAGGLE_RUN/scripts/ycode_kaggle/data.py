"""Training data: deterministic per-round datasets, a fixed validation set, optional attached datasets, leakage checks.

Everything is derived from seeds, so a resumed run (or a second run) rebuilds byte-identical data:

* round ``r`` is the repository's leak-free production mix with data seed ``seed_base + r``;
* the validation set is the same generator with seed ``VAL_SEED`` (never a training seed);
* the evaluation sets (bench, dev, unseen-v1, the suite) are code-defined and fingerprinted;
* an attached dataset (``--external``) is admitted only with a declared permissive licence, and only after
  syntax, duplicate and held-out-contamination filters; every rejection is counted in the audit.

Held-out checks use the repository's own machinery (`ycode.lm.datacheck`, `ycode.lm.leakage`): an answer that
computes a benchmark, dev or unseen item (alpha-renamed skeleton or probe-based behavioural equivalence) is removed.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import re
from pathlib import Path

from ycode_kaggle import suite_v1
from ycode_kaggle.common import Log, read_json, sha256_file, write_json

VAL_SEED = 9001
SEED_BASE = 2000
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "cc0-1.0", "cc-by-4.0", "psf-2.0", "unlicense",
              "isc", "0bsd"}
SHINGLE = 8


# ------------------------------------------------------------------ options (documented arms)
def arm_options(arm: str) -> dict:
    """Data options of an arm. ``production`` is the repository's leak-free production mix (replay off: the original
    replay rows are lost). ``diverse`` adds the idiom curriculum (verified programs, several phrasings) and the
    string families, the options earlier experiments (V6, V12, V13) built to widen coverage."""
    from ycode.lm.rounddata import PRODUCTION

    base = {**PRODUCTION, "replay": 0}
    if arm == "production":
        return base
    if arm == "diverse":
        return {**base, "idioms_write": 2, "idioms_bugfix": 1, "idioms_contrast": 1, "idioms_io": 0.3,
                "idioms_select": None, "dedup": True, "spec_first": False}
    raise ValueError(f"unknown arm {arm!r}")


def round_seed(r: int, base: int = SEED_BASE) -> int:
    return base + r


# ----------------------------------------------------------------------------- build
def _examples(seed: int, options: dict):
    from ycode.lm.rounddata import DEFAULTS, round_examples_tagged

    return round_examples_tagged(seed, {**DEFAULTS, **options})


def build_round(out_dir: Path, seed: int, tokenizer: Path, options: dict, *, extra=None, log: Log | None = None) -> dict:
    """Write one round's SFT data. ``extra`` is a list of (InstructionExample, source_name) from ``load_external``.

    The repository's held-out cleaning runs as usual, and so does the suite filter (``suite_filter``): any answer
    that is, or computes, a suite reference solution is removed before the data is written."""
    from ycode.lm.rounddata import write_round_dataset

    log = log or Log()
    out_dir = Path(out_dir)
    with suite_filter() as dropped_log:
        if not extra:
            manifest = write_round_dataset(out_dir, seed, tokenizer, replay_dir=None, options=options, log=lambda m: None)
            manifest["external_examples"] = 0
        else:
            from ycode.lm.basics import write_basics_dataset
            from ycode.lm.datacheck import clean_examples
            from ycode.lm.rounddata import DEFAULTS

            o = {**DEFAULTS, **options}
            examples, tags = _examples(seed, options)
            examples = list(examples) + [e for e, _ in extra]
            tags = list(tags) + [f"external:{name}" for _, name in extra]
            kept, removed = clean_examples(examples, dedup=o["dedup"], contradictions=o["contradictions"], held_out=True)
            dropped = {r.index for r in removed}
            kept_tags = [t for i, t in enumerate(tags) if i not in dropped]
            info = write_basics_dataset(out_dir, tokenizer, replay_dir=None, replay=0, seed=seed, examples=kept,
                                        log=lambda m: None, tags=kept_tags)
            reasons: dict[str, int] = {}
            for r in removed:
                reasons[r.reason] = reasons.get(r.reason, 0) + 1
            manifest = {"seed": seed, "options": o, "generated": len(examples), "kept": len(kept), "removed": reasons,
                        "external_examples": len(extra), **info,
                        "files": {n: sha256_file(out_dir / n) for n in ("sft_tokens.bin", "sft_mask.bin", "sft_index.npy")}}
    manifest["suite_filter_removed"] = dropped_log["removed"]
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def build_validation(out_dir: Path, tokenizer: Path, builder=None) -> dict:
    """The fixed held-out validation set (data seed VAL_SEED, production options)."""
    if (out_dir / "manifest.json").is_file():
        return read_json(out_dir / "manifest.json")
    return (builder or build_round)(out_dir, VAL_SEED, tokenizer, arm_options("production"))


def build_small(out_dir: Path, seed: int, tokenizer: Path, options: dict, n: int = 600) -> dict:
    """A quick dataset (the first ``n`` generated examples, no cleaning) for sanity checks and tests only."""
    from ycode.lm.basics import write_basics_dataset

    examples, tags = _examples(seed, options)
    info = write_basics_dataset(out_dir, tokenizer, replay_dir=None, replay=0, seed=seed, examples=list(examples)[:n],
                                log=lambda m: None, tags=list(tags)[:n])
    return {"seed": seed, "examples": min(n, len(examples)), **info}


# ------------------------------------------------------------------ suite filter (removes suite-equivalent answers)
def suite_items():
    """The suite's items as the repository's HeldOutItem (for its behavioural-equivalence check)."""
    from ycode.lm.leakage import HeldOutItem

    out = []
    for it in suite_v1.ITEMS:
        m = re.search(rf"def {re.escape(it.name)}\(([^)]*)\)", it.reference)
        if not m:  # a class item: matched by code only
            continue
        params = [p for p in (x.strip() for x in m.group(1).split(",")) if p]
        out.append(HeldOutItem("suite", it.name, len(params), it.tests, it.reference))
    return out


@contextlib.contextmanager
def suite_filter():
    """While active, ``ycode.lm.datacheck.clean_examples`` also drops answers equal (alpha-renamed) or behaviourally
    equivalent to a suite reference. Yields a dict whose ``removed`` counts what it dropped."""
    from ycode.lm import datacheck
    from ycode.lm.evaluate import extract_code
    from ycode.lm.leakage import answer_functions, behaviour_leaks

    original = datacheck.clean_examples
    state = {"removed": 0, "matches": {}}
    keys, items = eval_reference_keys(), suite_items()

    def patched(examples, **kwargs):
        kept, removed = original(examples, **kwargs)
        gone = {r.index for r in removed}
        extra = []
        survivors = [(i, ex) for i, ex in enumerate(examples) if i not in gone]
        by_code: dict[str, str] = {}
        for lk in behaviour_leaks(answer_functions(ex.response for _, ex in survivors), items, near=1.0):
            by_code.setdefault(lk.source, f"suite {lk.item} <- {lk.function}")
        for i, ex in survivors:
            hit = None
            for block in _code_blocks(ex.response):
                k = _alpha_key(block)
                if k and k in keys and keys[k].startswith("suite:"):
                    hit = f"suite {keys[k]} (same code)"
                    break
            hit = hit or by_code.get(extract_code(ex.response))
            if hit:
                extra.append(datacheck.Removed(i, "suite equivalent", hit))
                state["matches"][hit] = state["matches"].get(hit, 0) + 1
        state["removed"] += len(extra)
        if not extra:
            return kept, removed
        gone |= {r.index for r in extra}
        return ([ex for i, ex in enumerate(examples) if i not in gone],
                sorted([*removed, *extra], key=lambda r: r.index))

    datacheck.clean_examples = patched
    try:
        yield state
    finally:
        datacheck.clean_examples = original


# ------------------------------------------------------------------------ leakage checks
def _alpha_key(code: str) -> str | None:
    """Source with every identifier renamed by first appearance and docstrings dropped: equal keys = same code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    names: dict[str, str] = {}

    class Rename(ast.NodeTransformer):
        def _n(self, name):
            return names.setdefault(name, f"v{len(names)}")

        def visit_FunctionDef(self, node):
            node.name = self._n(node.name)
            node.args.args = [ast.arg(arg=self._n(a.arg)) for a in node.args.args]
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) \
                    and isinstance(node.body[0].value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
            self.generic_visit(node)
            return node

        def visit_Name(self, node):
            node.id = self._n(node.id)
            return node

    try:
        return ast.dump(Rename().visit(tree), annotate_fields=False)
    except Exception:  # noqa: BLE001
        return None


def _code_blocks(text: str) -> list[str]:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return blocks or ([text] if "def " in text or "class " in text else [])


def eval_reference_keys() -> dict[str, str]:
    """alpha-key -> item label, for every reference solution of every held-out item and every suite item."""
    from ycode.lm.leakage import held_out_items

    keys = {}
    for it in held_out_items():
        k = _alpha_key(it.reference)
        if k:
            keys[k] = f"{it.split}:{it.name}"
    for it in suite_v1.ITEMS:
        k = _alpha_key(it.reference)
        if k:
            keys[k] = f"suite:{it.name}"
    return keys


def eval_names() -> set[str]:
    from ycode.lm.leakage import held_out_items

    return {it.name for it in held_out_items()} | {i.name for i in suite_v1.ITEMS}


def suite_leaks(examples, keys: dict[str, str] | None = None) -> list[dict]:
    """Training examples whose code is (up to renaming) a held-out or suite reference solution."""
    keys = keys if keys is not None else eval_reference_keys()
    out = []
    for i, ex in enumerate(examples):
        for block in _code_blocks(ex.response):
            k = _alpha_key(block)
            if k and k in keys:
                out.append({"index": i, "matches": keys[k], "prompt": ex.prompt[:120]})
                break
    return out


def _shingles(text: str, n: int = SHINGLE) -> set[str]:
    toks = re.findall(r"\w+|[^\w\s]", text.lower())
    return {" ".join(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1))}


def eval_shingles() -> set[str]:
    from ycode.lm.evalsets import eval_items

    s: set[str] = set()
    for split in ("bench", "dev", "unseen", "unseen2"):
        for it in eval_items(split):
            s |= _shingles(it.prompt) | _shingles(it.tests)
    for it in suite_v1.ITEMS:
        s |= _shingles(it.prompt) | _shingles(it.tests) | _shingles(it.reference)
    return s


# ------------------------------------------------------------------ external (attached) data
def load_external(spec: dict, *, log: Log | None = None) -> tuple[list, dict]:
    """Read, filter and audit one attached dataset. Returns (examples as (InstructionExample, source), audit).

    ``spec``: name, path (jsonl), prompt_field, response_field, license (SPDX id), url, optional max_examples."""
    from ycode.lm.data import InstructionExample
    from ycode.lm.datacheck import find_held_out_equivalents

    log = log or Log()
    audit = {"name": spec.get("name"), "path": str(spec.get("path")), "license": spec.get("license"),
             "url": spec.get("url"), "read": 0, "rejected": {}, "kept": 0}
    lic = str(spec.get("license", "")).strip().lower()
    if lic not in PERMISSIVE:
        audit["rejected"]["licence not on the permissive allow-list"] = "all"
        audit["status"] = "REFUSED"
        log(f"external dataset {spec.get('name')}: licence {spec.get('license')!r} is not on the allow-list; refused")
        return [], audit
    bad = audit["rejected"]
    keys, names, held = eval_reference_keys(), eval_names(), eval_shingles()
    seen: set[str] = set()
    out = []
    for line in Path(spec["path"]).read_text().splitlines():
        if not line.strip():
            continue
        audit["read"] += 1
        try:
            row = json.loads(line)
            prompt, response = str(row[spec["prompt_field"]]), str(row[spec["response_field"]])
        except (json.JSONDecodeError, KeyError):
            bad["malformed row"] = bad.get("malformed row", 0) + 1
            continue
        if not (10 <= len(prompt) <= 2000 and 10 <= len(response) <= 4000):
            bad["length out of range"] = bad.get("length out of range", 0) + 1
            continue
        blocks = _code_blocks(response)
        if blocks and not all(_alpha_key(b) for b in blocks):
            bad["code does not parse"] = bad.get("code does not parse", 0) + 1
            continue
        digest = hashlib.sha256((prompt + "\0" + response).encode()).hexdigest()
        if digest in seen:
            bad["exact duplicate"] = bad.get("exact duplicate", 0) + 1
            continue
        seen.add(digest)
        if any((_alpha_key(b) in keys) for b in blocks):
            bad["same code as a held-out/suite reference"] = bad.get("same code as a held-out/suite reference", 0) + 1
            continue
        ps = _shingles(prompt + "\n" + response)
        if ps and len(ps & held) / len(ps) >= 0.5:
            bad["8-gram overlap with held-out text"] = bad.get("8-gram overlap with held-out text", 0) + 1
            continue
        if any(re.search(rf"\b(def|class) {re.escape(n)}\b", response) for n in names):
            bad["defines a held-out item's name"] = bad.get("defines a held-out item's name", 0) + 1
            continue
        out.append(InstructionExample(prompt=prompt, response=response))
        if spec.get("max_examples") and len(out) >= spec["max_examples"]:
            break
    # behavioural equivalence to a held-out item (the repository's probe-based check)
    removed = find_held_out_equivalents(out) if out else []
    for r in removed:
        bad["behaviourally equivalent to a held-out item"] = bad.get("behaviourally equivalent to a held-out item", 0) + 1
    drop = {r.index for r in removed}
    out = [e for i, e in enumerate(out) if i not in drop]
    audit["kept"] = len(out)
    audit["status"] = "OK"
    return [(e, spec["name"]) for e in out], audit


# ------------------------------------------------------------------------------ manifests
def dataset_manifest(*, arms: dict[str, dict], seed_base: int, tokenizer: Path, external_audits: list[dict],
                     sample_rounds: int = 3) -> dict:  # sample_rounds=0 skips the (slow) per-round leak counts
    """What the training data is, with leakage counts measured on ``sample_rounds`` rounds."""
    keys = eval_reference_keys()
    rounds = []
    for arm, options in arms.items():
        for r in range(1, sample_rounds + 1):
            ex, tags = _examples(round_seed(r, seed_base), options)
            groups: dict[str, int] = {}
            for t in tags:
                groups[t.split(":")[0]] = groups.get(t.split(":")[0], 0) + 1
            rounds.append({"arm": arm, "round": r, "seed": round_seed(r, seed_base), "examples": len(ex),
                           "by_source": groups, "suite_or_heldout_code_matches": len(suite_leaks(ex, keys))})
    from ycode.lm.evalsets import manifest as eval_manifest

    return {"generator_options": arms, "seed_base": seed_base, "validation_seed": VAL_SEED,
            "tokenizer_sha256": sha256_file(tokenizer), "sampled_rounds": rounds,
            "external": external_audits, "evaluation_sets": eval_manifest(), "suite": suite_v1.manifest()}


def split_manifest(*, seed_base: int, rounds: int, tokenizer: Path | None = None) -> dict:
    return {"rule": "round r trains on the production generator with data seed seed_base + r; the validation set uses "
                    "VAL_SEED; evaluation sets are code-defined and never generated from a training seed; inside "
                    "each round the first 5% of examples (after the generator's own fixed order) are the in-run "
                    "validation split used for the trainer's val loss",
            "seed_base": seed_base, "train_seeds": [round_seed(r, seed_base) for r in range(1, rounds + 1)],
            "validation_seed": VAL_SEED, "train_seed_disjoint_from_validation": VAL_SEED not in
            [round_seed(r, seed_base) for r in range(1, rounds + 1)],
            "inrun_val_fraction": 0.05, "selection_sets": ["dev (clean view)", "unseen-v1"],
            "report_only_sets": ["bench", "suite-v1"], "sealed": ["unseen-v2 (not used by this run)"]}


def build_quick(out_dir, seed, tokenizer, options, n: int = 200) -> dict:
    """Module-level (picklable) quick dataset builder for smoke runs and sanity data."""
    return build_small(Path(out_dir), seed, Path(tokenizer), options, n=n)
