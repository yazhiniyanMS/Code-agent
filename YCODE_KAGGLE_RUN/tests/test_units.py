"""Unit tests for the pure parts: guard, planner, suite integrity and leakage, data splits, report verdict, secrets."""

from __future__ import annotations

import json
import re

import pytest

from ycode_kaggle import common, guard, plan, report, suite_v1


# ------------------------------------------------------------------------------ guard
def rows(losses, norms=None):
    norms = norms or [1.0] * len(losses)
    return [{"step": i + 1, "loss": l, "grad_norm": g, "tok_per_s": 1000.0} for i, (l, g) in enumerate(zip(losses, norms))]


def test_guard_clean_run_has_no_findings():
    assert guard.check_metrics(rows([2.0 - 0.01 * i for i in range(40)])) == []


def test_guard_nan_loss_is_fatal():
    f = guard.check_metrics(rows([2.0] * 10 + [float("nan")]))
    assert guard.fatal(f) and f[0]["kind"] == "nan_loss"


def test_guard_loss_spike_and_grad_explosion_are_fatal():
    f = guard.check_metrics(rows([1.0] * 12 + [9.0]))
    assert f and f[0]["kind"] == "loss_spike"
    f = guard.check_metrics(rows([1.0] * 12, [1.0] * 11 + [500.0]))
    assert f and f[0]["kind"] == "grad_explosion"


def test_guard_small_noise_is_not_a_spike():
    assert not guard.fatal(guard.check_metrics(rows([1.0, 1.2, 0.9, 1.3, 1.1, 1.0, 1.4, 1.2, 0.95, 1.5])))


def test_guard_vanishing_gradient_is_a_warning():
    f = guard.check_metrics(rows([1.0] * 20, [1e-9] * 20))
    assert f and f[0]["kind"] == "vanishing_gradient" and not guard.fatal(f)


def test_validation_degradation_and_overfitting():
    assert guard.fatal(guard.check_validation(1.2, 1.0, []))
    f = guard.check_validation(0.9, 0.5, [0.5, 0.6, 0.7], patience=3)
    assert {x["kind"] for x in f} == {"val_degradation", "overfitting"}
    mild = guard.check_validation(0.72, 0.7, [0.6, 0.65, 0.7], patience=3)       # rising, but not 10% above the best
    assert [x["kind"] for x in mild] == ["overfitting"] and not guard.fatal(mild)
    assert guard.check_validation(None, 1.0, []) == []


def test_low_gpu_utilization_is_reported():
    f = guard.check_throughput(rows([1.0] * 5), [5, 6, 7, 4, 5, 6])
    assert f and f[0]["kind"] == "low_gpu_utilization"


def test_early_stopper_uses_metric_not_epochs():
    s = guard.EarlyStopper(patience=2, min_delta=1.0)
    assert s.update(5) == (True, False)
    assert s.update(5.5) == (False, False)     # gain below min_delta
    assert s.update(5.9) == (False, True)      # second miss: stop
    s2 = guard.EarlyStopper(patience=2, min_delta=1.0)
    s2.load(s.state())
    assert s2.best == 5 and s2.bad == 2


# ------------------------------------------------------------------------------ planner
def hw(gpus):
    return {"gpus": gpus}


def g(mem, bf16, name="x"):
    return {"name": name, "memory_gb": mem, "bf16": bf16, "index": 0}


def test_planner_no_gpu_only_smoke_candidate():
    c = plan.candidates(hw([]))
    assert len(c) == 1 and c[0]["device"] == "cpu"


def test_planner_t4_x2_prefers_fp16_fsdp_and_never_lion():
    c = plan.candidates(hw([g(15.0, False, "T4"), g(15.0, False, "T4")]))
    assert c[0]["id"] == "v5-muon-fsdp" and c[0]["precision"] == "fp16" and c[0]["shard"] and c[0]["nproc"] == 2
    assert all(x["optimizer"] != "lion" for x in c)          # the trainer forbids Lion with fp16
    assert c[-1]["id"] == "v4-adamw"                         # a fallback always exists


def test_planner_single_16gb_without_bf16_trains_top_layers_only():
    c = plan.candidates(hw([g(16.0, False, "P100")]))
    ids = [x["id"] for x in c]
    assert "v5-muon-fsdp" not in ids and "v5-adamw-single" not in ids
    assert any(i.startswith("v5-top") for i in ids)


def test_planner_large_bf16_gpu_tries_full_adamw_first():
    c = plan.candidates(hw([g(80.0, True, "A100")]))
    assert c[0]["id"] == "v5-adamw-single" and c[0]["precision"] == "bf16"
    assert any(x["id"] == "v5-lion-single" for x in c)


def test_estimates_respect_memory_limit():
    for gpus in ([g(16.0, False)], [g(24.0, True)], [g(15.0, False), g(15.0, False)]):
        for cand in plan.candidates(hw(gpus)):
            if cand["est_gb"] is not None:
                assert cand["est_gb"] <= gpus[0]["memory_gb"] * 0.92


def test_steps_for_budget_from_measured_speed():
    r = plan.steps_for_budget(8 * 3600, 2.0, round_minutes=15)
    assert r["steps_per_round"] == 450 and r["rounds_in_budget"] == 32
    assert plan.steps_for_budget(1000, 100.0)["steps_per_round"] == 40      # floor


# ------------------------------------------------------------------------------ suite
def test_suite_has_seven_categories_of_seven():
    assert suite_v1.category_counts() == {c: 7 for c in "ABCDEFG"}
    names = [i.name for i in suite_v1.ITEMS]
    assert len(set(names)) == len(names)


def test_suite_references_pass_and_wrong_code_fails():
    from ycode.lm.evaluate import run_tests

    for it in suite_v1.ITEMS:
        assert run_tests(it.reference, it.tests), f"reference of {it.name} fails its own tests"
        m = re.search(r"```python\n(.*?)```", it.prompt, re.S)
        wrong = m.group(1) if m else (f"class {it.name}:\n    pass\n" if it.reference.startswith("class")
                                      else f"def {it.name}(*a, **k):\n    return None\n")
        assert not run_tests(wrong, it.tests), f"{it.name}: a stub or the buggy code passes the tests"


def test_suite_source_constraints_are_enforced():
    from ycode.lm.evaluate import run_tests

    it = next(i for i in suite_v1.ITEMS if i.name == "smallest_two")
    cheat = "def smallest_two(nums):\n    s = sorted(nums)\n    return (s[0], s[1])\n"
    assert not run_tests(cheat, it.tests)
    it = next(i for i in suite_v1.ITEMS if i.name == "even_squares")
    loop = "def even_squares(nums):\n    out = []\n    for n in nums:\n        if n % 2 == 0:\n            out.append(n * n)\n    return out\n"
    assert not run_tests(loop, it.tests)


# ------------------------------------------------------------------------------ data
def test_arm_options_are_valid_generator_options():
    from ycode.lm.rounddata import DEFAULTS

    from ycode_kaggle import data as D

    for arm in ("production", "diverse"):
        assert set(D.arm_options(arm)) <= set(DEFAULTS)
    assert D.arm_options("production")["replay"] == 0
    with pytest.raises(ValueError):
        D.arm_options("nope")


def test_split_is_deterministic_and_disjoint():
    from ycode_kaggle import data as D

    a = D.split_manifest(seed_base=2000, rounds=50)
    assert a == D.split_manifest(seed_base=2000, rounds=50)
    assert a["train_seed_disjoint_from_validation"] and D.VAL_SEED not in a["train_seeds"]
    assert "unseen-v2" in " ".join(a["sealed"])


def test_alpha_key_equates_renamed_code_and_ignores_docstrings():
    from ycode_kaggle import data as D

    a = 'def f(x, y):\n    """doc"""\n    return x + y\n'
    b = "def g(p, q):\n    return p + q\n"
    c = "def g(p, q):\n    return p - q\n"
    assert D._alpha_key(a) == D._alpha_key(b) != D._alpha_key(c)


def test_suite_leaks_finds_the_training_generators_copies():
    from ycode.lm.data import InstructionExample

    from ycode_kaggle import data as D

    ex = [InstructionExample("Write a Python function `area_rectangle(a, b)`", "```python\ndef area_rectangle(a, b):\n    return a * b\n```"),
          InstructionExample("other", "```python\ndef unrelated(a):\n    return a + 1\n```")]
    assert [m["index"] for m in D.suite_leaks(ex)] == [0]


def test_external_data_refused_without_permissive_licence(tmp_path):
    from ycode_kaggle import data as D

    f = tmp_path / "x.jsonl"
    f.write_text(json.dumps({"q": "write add" * 3, "a": "def add(a,b): return a+b" * 2}) + "\n")
    ex, audit = D.load_external({"name": "x", "path": str(f), "prompt_field": "q", "response_field": "a",
                                 "license": "GPL-3.0", "url": "u"})
    assert ex == [] and audit["status"] == "REFUSED"
    ex, audit = D.load_external({"name": "x", "path": str(f), "prompt_field": "q", "response_field": "a",
                                 "license": "", "url": "u"})
    assert ex == [] and audit["status"] == "REFUSED"


def test_external_data_filters_duplicates_unparseable_and_heldout_copies(tmp_path):
    from ycode_kaggle import data as D

    rows = [
        {"q": "Write a function that doubles a number n", "a": "```python\ndef twice_it(n):\n    return n * 2\n```"},
        {"q": "Write a function that doubles a number n", "a": "```python\ndef twice_it(n):\n    return n * 2\n```"},   # exact dup
        {"q": "Write something broken for me please", "a": "```python\ndef broken(:\n```"},                               # no parse
        {"q": "Write the rectangle area function please", "a": "```python\ndef area_rectangle(w, h):\n    return w * h\n```"},  # suite ref
        {"q": "short", "a": "x"},                                                                                        # length
    ]
    f = tmp_path / "x.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ex, audit = D.load_external({"name": "t", "path": str(f), "prompt_field": "q", "response_field": "a",
                                 "license": "MIT", "url": "https://example.invalid"})
    assert audit["status"] == "OK" and audit["read"] == 5
    assert audit["rejected"]["exact duplicate"] == 1
    assert audit["rejected"]["code does not parse"] == 1
    assert audit["rejected"]["length out of range"] == 1
    assert any("reference" in k or "held-out" in k for k in audit["rejected"])
    assert len(ex) == 1


# ------------------------------------------------------------------------------ report / common
def res(metric, suite=2, val=1.0, syn=100, ans=100):
    return {"selection_metric": metric, "suite": {"points": suite}, "heldout": {"val_loss": val},
            "dev": {"syntax_valid": syn, "answers": ans}, "unseen": {"points": 0, "syntax_valid": 0, "answers": 0}}


def test_verdict_rule():
    assert report.verdict(res(10), res(14, val=0.8))["verdict"] == "IMPROVED"
    assert report.verdict(res(10), res(11, val=0.8))["verdict"] == "INCONCLUSIVE"      # below +3: not resolvable
    assert report.verdict(res(10), res(14, suite=1, val=0.8))["verdict"] == "INCONCLUSIVE"
    assert report.verdict(res(10), res(14, val=1.2))["verdict"] == "INCONCLUSIVE"
    assert report.verdict(res(10), res(9))["verdict"] == "WORSE"
    assert report.verdict({}, {})["verdict"] == "NOT EVALUATED"


def test_scrub_removes_credentials():
    text = "token hf_" + "a" * 30 + " and KGAT_" + "b" * 20 + " and api_key=" + "c" * 12
    out = common.scrub(text)
    assert "hf_a" not in out and "KGAT_b" not in out and "c" * 12 not in out


def test_atomic_json_never_leaves_partial_file(tmp_path):
    p = tmp_path / "s.json"
    common.write_json(p, {"a": 1})
    common.write_json(p, {"a": 2})
    assert json.loads(p.read_text()) == {"a": 2} and not list(tmp_path.glob("*.tmp"))
