"""Experiment report from a finished (or stopped) run. Every number comes from a results file; the verdict is rule-based.

Decision rule, fixed before any result exists (so it cannot be tuned to the outcome):

* IMPROVED   - selection metric (dev clean + unseen-v1, out of 97) up by at least 3 points, AND the held-out suite
               does not lose passes, AND the syntax-valid rate on the three repository sets does not fall by more
               than 2 points, AND held-out validation loss is lower.
* WORSE      - selection metric lower than the baseline's.
* INCONCLUSIVE - anything else (including a gain below 3 points, which this evaluation cannot tell from noise: the sets
               are small and each model was decoded once, greedily).

"Generalization improved" is stated separately: unseen-v1 up by at least 3, or suite categories A-G up by at least 3 in total.
"""

from __future__ import annotations

import csv
from pathlib import Path

from ycode_kaggle import suite_v1
from ycode_kaggle.common import read_json

MIN_GAIN = 3


def verdict(base: dict, new: dict) -> dict:
    sb, sn = base.get("selection_metric"), new.get("selection_metric")
    if sb is None or sn is None:
        return {"verdict": "NOT EVALUATED", "reasons": ["a selection metric is missing"]}

    def syntax(res):
        n = sum(res[s]["answers"] for s in ("dev", "unseen", "bench") if s in res)
        v = sum(res[s]["syntax_valid"] for s in ("dev", "unseen", "bench") if s in res)
        return v / n if n else None

    reasons = []
    gain = sn - sb
    suite_ok = base.get("suite") and new.get("suite") and new["suite"]["points"] >= base["suite"]["points"]
    syn_b, syn_n = syntax(base), syntax(new)
    syn_ok = syn_b is None or syn_n is None or syn_n >= syn_b - 0.02
    loss_ok = ("heldout" in base and "heldout" in new and new["heldout"]["val_loss"] < base["heldout"]["val_loss"])
    reasons.append(f"selection metric {sb:g} -> {sn:g} ({gain:+g}; threshold +{MIN_GAIN})")
    reasons.append(f"suite does not lose passes: {bool(suite_ok)}")
    reasons.append(f"syntax-valid rate within 2 points: {syn_ok}")
    reasons.append(f"held-out validation loss lower: {bool(loss_ok)}")
    if gain < 0:
        v = "WORSE"
    elif gain >= MIN_GAIN and suite_ok and syn_ok and loss_ok:
        v = "IMPROVED"
    else:
        v = "INCONCLUSIVE"
    gen = (new["unseen"]["points"] - base["unseen"]["points"]) if "unseen" in base and "unseen" in new else 0
    suite_gain = (new["suite"]["points"] - base["suite"]["points"]) if base.get("suite") and new.get("suite") else 0
    return {"verdict": v, "reasons": reasons, "generalization_improved": gen >= MIN_GAIN or suite_gain >= MIN_GAIN,
            "unseen_change": gen, "suite_change": suite_gain}


def _csv_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open())) if path.is_file() else []


def build(root: Path) -> str:
    root = Path(root)
    st = read_json(root / "state" / "run_state.json", {}) or {}
    env = read_json(root / "logs" / "environment.json", {}) or {}
    base = read_json(root / "evaluation" / "baseline_results.json")
    new = read_json(root / "evaluation" / "trained_results.json")
    cmp = read_json(root / "evaluation" / "comparison.json")
    sanity = read_json(root / "logs" / "sanity_report.json", []) or []
    pilots = read_json(root / "logs" / "pilot_results.json", []) or []
    rounds = [r for r in _csv_rows(root / "logs" / "rounds.csv") if r.get("status") not in ("evaluated",)]
    L: list[str] = []
    A = L.append
    A(f"# Experiment report: {st.get('experiment_id', 'unknown')}\n")
    if not (base and new and cmp):
        A("**Status: the run did not finish.** No claim of improvement is made.\n")
        if st.get("stopped"):
            A(f"Stopped: {st['stopped']}\n")
    v = verdict(base, new) if base and new else {"verdict": "NOT EVALUATED", "reasons": []}
    A(f"**Verdict (rule fixed in advance, see `report.py`): {v['verdict']}**\n")
    for r in v["reasons"]:
        A(f"- {r}")
    A("\n## Experiment\n")
    gpus = ", ".join(f"{g['name']} ({g['memory_gb']} GB)" for g in env.get("gpus", [])) or "none"
    A(f"- Experiment ID: `{st.get('experiment_id')}`; started {st.get('created_utc')}")
    A(f"- GPU: {gpus}; torch {env.get('torch')}, CUDA {env.get('cuda_version')}, Python {env.get('python')}, "
      f"RAM {env.get('ram_total_gb')} GB")
    A(f"- Starting model: `{st.get('init_model')}`; training method: full or partial fine-tuning of the repository's "
      f"own trainer (`ycode.lm.cli sft`), candidate `{st.get('candidate')}`, arm `{st.get('arm')}`, learning rate {st.get('lr')}")
    A(f"- Rounds completed: {st.get('rounds_done')}; optimizer steps: {st.get('global_step')}; "
      f"wall-clock used: {st.get('elapsed_seconds_prior', 0) / 3600:.2f} h over {len(st.get('sessions', []))} session(s)")
    A("\n## Sanity check\n")
    for rep in sanity:
        bad = [k for k, c in rep["checks"].items() if not c["ok"]]
        A(f"- `{rep['candidate']}`: {'PASSED' if rep['passed'] else 'FAILED (' + ', '.join(bad) + ')'}; measured "
          f"{rep['measured'].get('tokens_per_second')} tok/s, peak GPU memory {rep['measured'].get('peak_gpu_mem_mb')} MB")
    if pilots:
        A("\n## Pilots (selection metric = dev clean + unseen-v1)\n")
        A("| arm | learning rate | metric | dev clean | unseen | held-out loss |\n| --- | ---: | ---: | ---: | ---: | ---: |")
        for p in pilots:
            A(f"| {p['arm']} | {p['lr']:g} | {p['metric']:g} | {p.get('dev_clean', '')} | {p.get('unseen', '')} | "
              f"{p.get('val_loss') if p.get('val_loss') is None else round(p['val_loss'], 4)} |")
    A("\n## Training\n")
    if rounds:
        ok = [r for r in rounds if r.get("status") == "ok"]
        if ok:
            A(f"- First round train loss {ok[0]['train_loss_first']} -> last round {ok[-1]['train_loss_last']}; "
              f"best held-out round validation loss {st.get('best_val')}")
            tokens = sum(float(r['tokens']) for r in ok if r.get("tokens"))
            A(f"- Tokens processed: {tokens:,.0f}; last round throughput {ok[-1]['tokens_per_s']} tok/s")
        failed = [r for r in rounds if r.get("status") not in ("ok", "")]
        A(f"- Failed or unstable rounds: {len(failed)}" + (" (" + ", ".join(f"r{r['round']}:{r['status']}" for r in failed) + ")" if failed else ""))
    pre = (st.get("phases") or {}).get("pretrain")
    if pre:
        if pre.get("skipped"):
            A("- Continued pretraining: skipped.")
        else:
            A(f"- Continued pretraining: {pre.get('rounds')} rounds; best held-out bits per byte {pre.get('best_bpb')} vs the baseline's "
              f"{pre.get('baseline_bpb')}; instruction tuning started from the pretrained checkpoint: {pre.get('used_for_sft')}; "
              f"stopped by {pre.get('stopped_by')}.")
    A(f"- Events: " + (", ".join(f"{e['kind']}" for e in st.get("events", [])) or "none"))
    A("\n## Benchmark comparison\n")
    if cmp:
        from ycode_kaggle.evals import render_comparison

        A(render_comparison(cmp))
        A("\nSelection used dev (clean view) + unseen-v1 only; the benchmark and the suite were never used to choose.")
    else:
        A("not available: the run did not reach the final evaluation.")
    A("\n## Conclusions\n")
    if base and new:
        A(f"- Did the model improve? **{v['verdict']}**. Generalization improved: **{v.get('generalization_improved')}** "
          f"(unseen-v1 {v.get('unseen_change'):+d}, suite {v.get('suite_change'):+d}).")
        A("- Regressions are listed item by item in `evaluation/comparison.json`.")
        if cmp:
            A(f"- Regression rate: {cmp['regression_rate']}; items newly passed: {len(cmp['improvements'])}.")
        A("- Overfitting: judged from `logs/rounds.csv` (held-out validation loss per round) and the `overfitting` / "
          "`val_degradation` findings in `state/run_state.json`.")
        A("- Limits: one run, one seed, greedy decoding, small sets (62/53/65/49 items); differences of a few points are within "
          "what this evaluation can resolve. The dev items are one word away from trained task families, so a dev gain "
          "alone is not evidence of generalization.")
    A("\n## Measured versus estimated\n")
    A("Everything in the sections above is **MEASURED** by this run unless it appears in this list of **ESTIMATES**:\n")
    chosen = next((r for r in sanity if r.get("passed")), None)
    cands = {c["id"]: c for c in (read_json(root / "config" / "plan_candidates.json", []) or [])}
    if chosen:
        m = chosen["measured"]
        est = (cands.get(chosen["candidate"]) or {}).get("est_gb")
        A("| quantity | MEASURED in this run | ESTIMATE (planner or projection) |\n| --- | --- | --- |")
        A(f"| GPU memory of the chosen configuration `{chosen['candidate']}` | peak {m.get('peak_gpu_mem_mb')} MB (sanity run) | {est} GB (planner, used only to order candidates) |")
        A(f"| Training speed | {m.get('tokens_per_second')} tok/s over the sanity steps | any 'tokens in N hours' figure printed by the sanity report |")
        A(f"| Round length | {len(rounds)} rounds timed, see `logs/rounds.csv` | the planned minutes per round in `config/training_config.json` |")
    A("- Scores, losses, bits per byte, tokens processed, GPU utilization, inference speed: measured (files under `evaluation/` and `logs/`).")
    A("- Not measured anywhere: seed-to-seed variance (one run), statistical significance (none computed).")
    A("\n## Artifacts\n")
    for p in ("checkpoints/best", "checkpoints/latest", "checkpoints/baseline", "logs/training_log.csv", "logs/rounds.csv",
              "logs/gpu_log.csv", "evaluation/comparison.json", "dataset/dataset_manifest.json", "config/training_config.json"):
        A(f"- `{p}`: {'present' if (root / p).exists() else 'missing'}")
    return "\n".join(L) + "\n"
