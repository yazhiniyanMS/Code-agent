"""The resumable run: environment -> data -> baseline -> sanity -> pilots -> main loop -> final evaluation -> package.

State lives in ``<root>/state/run_state.json`` (atomic writes). Every phase is idempotent: a restarted session reads
the state, skips finished phases and continues the main loop from the last verified checkpoint. The unit of work in
the main loop is a *round*: one fresh deterministic dataset (data seed ``seed_base + r``) and ``steps_per_round``
optimizer steps. A round that is interrupted is repeated from the last verified checkpoint; at most one round is lost.

Failures never continue silently: a non-finite loss, a loss or gradient spike, or an out-of-memory error stops the
round, the weights stay at the last verified checkpoint, and the orchestrator lowers the learning rate (or the
micro-batch) and retries a bounded number of times before stopping the run with the reason recorded.
"""

from __future__ import annotations

import json
import shutil
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ycode_kaggle import corpus as C
from ycode_kaggle import data as D
from ycode_kaggle import diagnostics, evals, guard, plan, sanity, trainer
from ycode_kaggle.ckpt import CheckpointManager
from ycode_kaggle.common import (CsvLog, Log, dir_size_gb, free_gb, git_commit, read_json, sha256_dir, sha256_file,
                                 sha256_text, use_repo, write_json)

ROUND_COLUMNS = ["round", "global_step", "arm", "lr", "steps", "minutes", "train_loss_first", "train_loss_last",
                 "val_loss", "grad_norm_max", "tokens", "tokens_per_s", "gpu_util_mean", "gpu_mem_peak_mb",
                 "selection_metric", "status", "findings"]
STEP_COLUMNS = ["global_step", "round", "step_in_round", "loss", "lr", "grad_norm", "tokens", "tok_per_s",
                "elapsed_s_in_round"]
DEFAULT_CFG = {
    "seed_base": D.SEED_BASE, "wall_clock_hours": 8.5, "reserve_minutes": 75, "round_minutes": 20.0,
    "eval_every_rounds": 3, "save_every_rounds": 1, "periodic_every_rounds": 4, "periodic_every_minutes": None, "benchmark_every_hours": None, "keep_periodic": 1,
    "patience": 3, "min_delta": 1.0, "max_retries_per_round": 2, "lr_backoff": 0.5, "pilot_rounds": 2,
    "pilot_arms": ["production", "diverse"], "lr_override": None, "arm_override": None, "skip_pilots": False,
    "checkpoint_budget_gb": 17.0, "copy_baseline": False, "baseline_limit": None, "sanity_steps": 12,
    # continued pretraining on licence-filtered, decontaminated installed Python code (see corpus.py)
    "skip_pretrain": False, "pretrain_fraction": 0.5, "pretrain_max_mb": 300.0, "pretrain_round_minutes": 25.0,
    "pretrain_patience": 2, "bpb_min_delta": 0.003, "bpb_degrade": 1.03, "pretrain_anneal_mix": 0.1,
    "pretrain_steps_per_round": None, "corpus_builder": None, "manifest_sample_rounds": 2, "min_free_gb": None, "eval_limit": None, "main_max_rounds": None, "min_free_gb_round": 4.0, "bpb_max_chars": 600_000,
}
PRE_LR = {"lion": 3e-5, "adamw": 1e-4, "muon": 2e-4}   # lion: the project's own continued-pretraining rate for v5
ROUND_OVERHEAD_S = 300.0   # loading, saving, exporting and verifying a 1.5B checkpoint around every round
BASE_LR = {"lion": 6e-5, "adamw": 2e-5, "muon": 2e-4}   # lion: the CPU runs' recipe; adamw: usual for full fine-tuning


class Stop(Exception):
    pass


class Run:
    def __init__(self, cfg: dict, root: Path, work: Path, *, log: Log | None = None, data_builder=None, evaluator=None,
                 repo: Path | None = None, now=time.time) -> None:
        self.cfg = {**DEFAULT_CFG, **cfg}
        self.root, self.work = Path(root), Path(work)
        self.repo = repo or use_repo()
        self.now = now
        for d in ("state", "logs", "config", "dataset", "evaluation", "reports", "checkpoints"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)
        self.log = log or Log(self.root / "logs" / "run.log")
        self.state_path = self.root / "state" / "run_state.json"
        self.state = read_json(self.state_path, None) or self._new_state()
        self.mgr = CheckpointManager(self.root / "checkpoints", log=self.log, keep_periodic=self.cfg["keep_periodic"],
                                     budget_gb=self.cfg["checkpoint_budget_gb"])
        self.data_builder = data_builder or D.build_round
        self.evaluator = evaluator or evals.evaluate_model
        self.rounds_csv = CsvLog(self.root / "logs" / "rounds.csv", ROUND_COLUMNS)
        self.steps_csv = CsvLog(self.root / "logs" / "training_log.csv", STEP_COLUMNS)
        self.gpu_csv = CsvLog(self.root / "logs" / "gpu_log.csv", ["time_utc", "gpu_util_pct", "gpu_mem_mb"])
        self.stopper = guard.EarlyStopper(self.cfg["patience"], self.cfg["min_delta"])
        self.stopper.load(self.state.get("early_stop", {}))
        self.pre_stopper = guard.EarlyStopper(self.cfg["pretrain_patience"], self.cfg["bpb_min_delta"])
        self.pre_stopper.load(self.state.get("pre_early", {}))
        self.deadline: float | None = None

    # ------------------------------------------------------------------ state
    def _new_state(self) -> dict:
        eid = self.cfg.get("experiment_id") or f"ycode-kaggle-{time.strftime('%Y%m%d-%H%M', time.gmtime())}"
        return {"experiment_id": eid, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "phases": {}, "sessions": [], "rounds_done": 0, "global_step": 0, "lr": None, "arm": None,
                "candidate": None, "best_metric": None, "best_val": None, "val_history": [], "evals": [],
                "events": [], "stopped": None, "elapsed_seconds_prior": 0.0,
                "pre_rounds_done": 0, "best_bpb": None, "pre_lr": None, "sft_init": None}

    def save(self) -> None:
        # elapsed time is written on every save, not only on a clean exit: a killed run keeps its clock
        if getattr(self, "session_t0", None) is not None:
            self.state["elapsed_seconds_prior"] = self._prior + (self.now() - self.session_t0)
        self.state["early_stop"] = self.stopper.state()
        self.state["pre_early"] = self.pre_stopper.state()
        write_json(self.state_path, self.state)

    def event(self, kind: str, **detail) -> None:
        self.state["events"].append({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "kind": kind, **detail})
        self.save()

    def done(self, phase: str) -> bool:
        return bool(self.state["phases"].get(phase))

    def mark(self, phase: str, **info) -> None:
        self.state["phases"][phase] = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **info}
        self.save()

    # --------------------------------------------------------------- clock
    def start_clock(self) -> None:
        """The wall-clock budget counts the time of earlier sessions (a restart does not get a fresh 8.5 hours)."""
        self.session_t0 = self.now()
        total = self.cfg["wall_clock_hours"] * 3600
        used = self.state.get("elapsed_seconds_prior", 0.0)
        self._prior = used
        self.deadline = self.session_t0 + max(0.0, total - used)
        self.state["sessions"].append({"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                       "budget_left_s": round(total - used)})
        self.save()

    def tick(self) -> None:
        self.state["elapsed_seconds_prior"] = self.state.get("elapsed_seconds_prior", 0.0)  # kept; updated on exit

    def seconds_left(self) -> float:
        return (self.deadline - self.now()) if self.deadline else float("inf")

    def maybe_periodic(self, meta: dict, rounds_done: int | None) -> None:
        """Keep a periodic checkpoint: every ``periodic_every_minutes`` of wall-clock if set (e.g. hourly), else every
        ``periodic_every_rounds`` rounds. The clock is the run's total elapsed time, so it survives restarts."""
        minutes = self.cfg.get("periodic_every_minutes")
        if minutes:
            last = self.state.get("last_periodic_elapsed", 0.0)
            if self.elapsed_total() - last < minutes * 60:
                return
            self.state["last_periodic_elapsed"] = self.elapsed_total()
        elif rounds_done is None or rounds_done % self.cfg["periodic_every_rounds"] != 0:
            return
        self.mgr.save_periodic({**meta, "elapsed_hours": round(self.elapsed_total() / 3600, 2)})
        self.save()

    def maybe_benchmark(self) -> None:
        """Every ``benchmark_every_hours`` of run time: the full evaluation (bench, dev, unseen-v1, suite, held-out loss,
        bits per byte, speed) of the current best checkpoint, compared with the baseline. Report only: never used to choose."""
        hours = self.cfg.get("benchmark_every_hours")
        if not hours:
            return
        last = self.state.get("last_benchmark_elapsed", 0.0)
        if self.elapsed_total() - last < hours * 3600:
            return
        slot = self.mgr.slot("best") if self.mgr.usable("best") else self.mgr.slot("latest")
        if not slot.is_dir():
            return
        n = len(self.state.setdefault("benchmarks", [])) + 1
        out = self.root / "evaluation" / f"benchmark_{n:02d}"
        self.log(f"scheduled benchmark {n} of {slot.name} at {self.elapsed_total() / 3600:.1f} h ...")
        res = self.evaluator(slot, out, device=self.state["hardware"]["device"], data_val=self.work / "data_val",
                             log=self.log, bpb_texts=self.bpb_texts(), limit=self.cfg.get("eval_limit"))
        base = read_json(self.root / "evaluation" / "baseline_results.json")
        entry = {"n": n, "elapsed_hours": round(self.elapsed_total() / 3600, 2), "slot": slot.name,
                 "global_step": self.state["global_step"], "selection_metric": res.get("selection_metric"),
                 "bench": (res.get("bench") or {}).get("points"), "dev": (res.get("dev") or {}).get("points"),
                 "dev_clean": (res.get("dev") or {}).get("clean"), "unseen": (res.get("unseen") or {}).get("points"),
                 "suite": (res.get("suite") or {}).get("points")}
        if base:
            cmp = evals.compare(base, res)
            write_json(out / "comparison.json", cmp)
            (out / "comparison.md").write_text(evals.render_comparison(cmp))
        self.state["benchmarks"].append(entry)
        self.state["last_benchmark_elapsed"] = self.elapsed_total()
        self.save()
        self.log(f"benchmark {n}: {entry}")

    def elapsed_total(self) -> float:
        return self._prior + (self.now() - self.session_t0)

    def close_clock(self) -> None:
        self.save()

    # ------------------------------------------------------------- phases
    def phase_environment(self) -> None:
        if self.done("environment"):
            return
        hw = plan.environment_report()
        write_json(self.root / "logs" / "environment.json", hw)
        self.log("environment: " + json.dumps({k: hw[k] for k in ("python", "torch", "cuda_version", "device") if k in hw})
                 + f" gpus={[(g['name'], g['memory_gb']) for g in hw['gpus']]} ram={hw.get('ram_total_gb')} GB")
        cands = self.candidates_list(hw)
        write_json(self.root / "config" / "plan_candidates.json", cands)
        self.state["hardware"] = hw
        self.state["candidates"] = [c["id"] for c in cands]
        self.mark("environment", device=hw["device"], candidates=self.state["candidates"])

    def candidates_list(self, hw: dict | None = None) -> list[dict]:
        """The ordered candidate configurations: the planner's, unless the config pins its own (tests, CPU smoke)."""
        return self.cfg.get("candidates") or plan.candidates(hw or self.state["hardware"])

    def model_paths(self) -> tuple[Path, Path]:
        init = Path(self.cfg["init_model"])
        tok = self.work / "tokenizer.json"
        if not tok.is_file():
            from ycode.lm.train import load_checkpoint

            _, t, _ = load_checkpoint(init, "cpu")
            t.save(tok)
        return init, tok

    def phase_data(self) -> None:
        if self.done("data"):
            return
        init, tok = self.model_paths()
        arms = {a: D.arm_options(a) for a in ("production", "diverse")}
        audits = []
        for spec in self.cfg.get("external", []) or []:
            _, audit = D.load_external(spec, log=self.log)
            audits.append(audit)
        val_dir = self.work / "data_val"
        D.build_validation(val_dir, tok, builder=self.data_builder)
        manifest = D.dataset_manifest(arms=arms, seed_base=self.cfg["seed_base"], tokenizer=tok, external_audits=audits,
                                      sample_rounds=self.cfg["manifest_sample_rounds"])
        write_json(self.root / "dataset" / "dataset_manifest.json", manifest)
        write_json(self.root / "dataset" / "split_manifest.json",
                   D.split_manifest(seed_base=self.cfg["seed_base"], rounds=200))
        self.mark("data", tokenizer_sha256=sha256_file(tok))

    def phase_baseline(self) -> None:
        if self.done("baseline"):
            return
        init, _ = self.model_paths()
        t0 = self.now()
        self.log(f"evaluating the baseline {init} ...")
        res = self.evaluator(init, self.root / "evaluation" / "baseline", device=self.state["hardware"]["device"],
                             data_val=self.work / "data_val", log=self.log, limit=self.cfg.get("eval_limit") or self.cfg.get("baseline_limit"),
                             bpb_texts=self.bpb_texts())
        write_json(self.root / "evaluation" / "baseline_results.json", res)
        elapsed = self.now() - t0
        self.state["baseline_eval_seconds"] = round(elapsed)
        # the baseline slot: a hash manifest of the source (and a copy only when asked: output space is limited)
        slot = self.mgr.slot("baseline")
        slot.mkdir(parents=True, exist_ok=True)
        self.state["source_sha256"] = sha256_dir(init)
        write_json(slot / "baseline_pointer.json", {
            "source": str(init), "sha256_of_files": self.state["source_sha256"], "copied": False,
            "note": "the baseline is read from its source and never modified; set copy_baseline to copy it here"})
        if self.cfg["copy_baseline"]:
            shutil.copytree(init, self.mgr.slot("baseline_copy"), dirs_exist_ok=True)
        self.state["best_metric"] = None
        self.state["baseline_metric"] = res.get("selection_metric")
        self.mark("baseline", selection_metric=res.get("selection_metric"), seconds=round(elapsed))

    def reserve_seconds(self) -> float:
        base = self.state.get("baseline_eval_seconds") or 0
        return max(self.cfg["reserve_minutes"] * 60.0, 1.3 * base + 600)

    def candidate(self, cid: str | None = None) -> dict:
        cands = self.candidates_list()
        cid = cid or self.state.get("candidate")
        for c in cands:
            if c["id"] == cid:
                return {**c, **self.state.get("candidate_overrides", {})}
        raise KeyError(cid)

    def phase_sanity(self) -> None:
        if self.done("sanity"):
            return
        init, tok = self.model_paths()
        small = self.work / "data_sanity"
        D.build_small(small, 1, tok, D.arm_options("production"), n=400)
        reports = []
        for cand in self.candidates_list():
            model = Path(cand.get("init_model") or self.cfg["init_model"])
            if cand["model"]["name"] == "ycode-lm-v4" and not cand.get("init_model"):
                # a v4 candidate trains the starting model if that model is a v4, else the separate v4 fallback
                info = read_json(model / "info.json", {}) or {}
                is_v4 = (info.get("config") or {}).get("arch_version") == 4
                if self.cfg.get("v4_model"):
                    model = Path(self.cfg["v4_model"])
                elif not is_v4:
                    self.log(f"candidate {cand['id']} skipped: no v4 model path configured")
                    continue
            self.log(f"sanity check of candidate {cand['id']} ({cand['why']})")
            rep = sanity.run_sanity(cand, repo=self.repo, init=model, tokenizer=tok, work=self.work, small_data=small,
                                    lr=self.cfg.get("lr_override") or BASE_LR[cand["optimizer"]],
                                    steps=self.cfg["sanity_steps"], log=self.log,
                                    min_free_gb=(self.cfg["min_free_gb"] if self.cfg["min_free_gb"] is not None
                                                 else plan.disk_needed_gb(cand)))
            reports.append(rep)
            write_json(self.root / "logs" / "sanity_report.json", reports)
            diagnostics.write_sanity_report(self.root, self.state.get("hardware"), reports, self.cfg["wall_clock_hours"])
            logs_dst = self.root / "logs" / "sanity_logs"
            logs_dst.mkdir(parents=True, exist_ok=True)
            for f in (self.work / "sanity").glob("*_train.log"):
                shutil.copy2(f, logs_dst / f.name)
            self.log(f"sanity {cand['id']}: " + ("PASSED" if rep["passed"] else "FAILED: " + ", ".join(
                k for k, v in rep["checks"].items() if not v["ok"])))
            if rep["passed"]:
                m = rep["measured"]
                self.state["candidate"] = cand["id"]
                self.state["init_model"] = str(model)
                self.state["seconds_per_step"] = m.get("seconds_per_step")
                self.state["sanity_tokens_per_second"] = m.get("tokens_per_second")
                self.mark("sanity", candidate=cand["id"], seconds_per_step=m.get("seconds_per_step"),
                          peak_gpu_mem_mb=m.get("peak_gpu_mem_mb"))
                return
        self.event("sanity_failed", reports=[r["candidate"] for r in reports])
        raise Stop("no candidate configuration passed the sanity check: see logs/sanity_report.json")

    # --------------------------------------------------------------- rounds
    def plan_steps(self, stage: str = "sft") -> int:
        key = "pretrain_steps_per_round" if stage == "pretrain" else "steps_per_round"
        if self.cfg.get(key):
            return int(self.cfg[key])
        sps = self.state.get("seconds_per_step") or 1.0
        minutes = self.cfg["pretrain_round_minutes"] if stage == "pretrain" else self.cfg["round_minutes"]
        return plan.steps_for_budget(1e9, sps, round_minutes=minutes)["steps_per_round"]

    def run_round(self, r: int, *, init: Path, arm: str, lr: float, out: Path, data_dir: Path, steps: int,
                  init_optim: bool, stage: str = "sft") -> dict:
        """Train one round into ``out``. Returns a record; raises nothing for training failures (status says)."""
        cand = self.candidate()
        shutil.rmtree(out, ignore_errors=True)
        seed = D.round_seed(r, self.cfg["seed_base"]) + (500 if stage == "pretrain" else 0)
        cmd = trainer.train_command(cand, data=data_dir, init=init, out=out, steps=steps, lr=lr, seed=seed,
                                    warmup=max(2, steps // 25), save_interval=max(10, steps // 3), init_optim=init_optim,
                                    repo=self.repo, stage=stage, anneal_mix=self.cfg["pretrain_anneal_mix"])
        t0 = self.now()
        with trainer.GpuMonitor(csv=self.gpu_csv) as mon:
            code, tail = trainer.run_streaming(cmd, self.root / "logs" / f"{'pre' if stage == 'pretrain' else 'sft'}_round_{r:03d}_train.log", cwd=self.repo,
                                               env={"PYTHONPATH": str(self.repo)},
                                               timeout=max(600.0, min(self.seconds_left(), 3 * 3600)))
        rnd = trainer.read_round(out) if out.exists() else {"rows": [], "val_loss": None, "summary": {}}
        rec = {"round": r, "arm": arm, "lr": lr, "steps": steps, "minutes": round((self.now() - t0) / 60, 2),
               "exit": code, "gpu": mon.summary(), "val_loss": rnd["val_loss"], "rows": rnd["rows"], "findings": []}
        if code != 0:
            rec["status"] = trainer.classify_failure(tail)
            rec["error_tail"] = tail[-600:]
            return rec
        findings = guard.check_metrics(rnd["rows"]) + guard.check_throughput(
            rnd["rows"], mon.util, expected_tok_s=self.state.get("sanity_tokens_per_second"))
        if rnd["val_loss"] is not None:
            findings += guard.check_validation(rnd["val_loss"], self.state.get("best_val"), self.state["val_history"],
                                               patience=self.cfg["patience"])
        rec["findings"] = findings
        rec["status"] = "unstable" if guard.fatal(findings) else "ok"
        return rec

    def handle_failure(self, label: str, r: int, rec: dict, retries: int, lr: float, *, track_lr: bool = True) -> float:
        """A failed or unstable round: record it, keep the last verified weights, back off, or stop after too many tries."""
        self.event("round_failed", label=label, round=r, status=rec["status"],
                   findings=[f["kind"] for f in rec["findings"]], retry=retries, lr=lr)
        self.log(f"[{label}] round {r} FAILED ({rec['status']}); weights stay at the last verified checkpoint")
        shutil.rmtree(self.work / f"round_out_{label}", ignore_errors=True)
        if retries > self.cfg["max_retries_per_round"]:
            raise Stop(f"round {r} failed {retries} times ({rec['status']}); stopping with the last verified "
                       "checkpoint intact")
        if rec["status"] == "oom":
            cand = self.candidate()
            if cand["optimizer"] == "lion" or cand["batch_size"] <= 1:
                raise Stop("out of memory with no smaller micro-batch available for this configuration")
            ov = self.state.setdefault("candidate_overrides", {})
            ov["batch_size"] = max(1, cand["batch_size"] // 2)
            ov["grad_accum"] = cand["grad_accum"] * 2
            self.log(f"out of memory: micro-batch {ov['batch_size']}, accumulation {ov['grad_accum']}")
        else:
            lr *= self.cfg["lr_backoff"]
            if track_lr:
                self.state["lr"] = lr
        self.save()
        return lr

    def log_round(self, rec: dict, sel: float | None = None) -> None:
        rows = rec["rows"]
        base = self.state["global_step"]
        for row in rows:
            self.steps_csv.append({"global_step": base + row["step"], "round": rec["round"], "step_in_round": row["step"],
                                   "loss": row["loss"], "lr": row["lr"], "grad_norm": row.get("grad_norm"),
                                   "tokens": row["tokens"], "tok_per_s": row["tok_per_s"],
                                   "elapsed_s_in_round": row["elapsed_s"]})
        self.rounds_csv.append({
            "round": rec["round"], "global_step": base + (rows[-1]["step"] if rows else 0), "arm": rec["arm"],
            "lr": rec["lr"], "steps": rec["steps"], "minutes": rec["minutes"],
            "train_loss_first": rows[0]["loss"] if rows else "", "train_loss_last": rows[-1]["loss"] if rows else "",
            "val_loss": rec["val_loss"] if rec["val_loss"] is not None else "",
            "grad_norm_max": max((r["grad_norm"] for r in rows if r.get("grad_norm") is not None), default=""),
            "tokens": rows[-1]["tokens"] if rows else "", "tokens_per_s": rows[-1]["tok_per_s"] if rows else "",
            "gpu_util_mean": rec["gpu"].get("util_mean") or "", "gpu_mem_peak_mb": rec["gpu"].get("mem_peak_mb") or "",
            "selection_metric": sel if sel is not None else "", "status": rec["status"],
            "findings": "; ".join(f"{f['kind']}@{f.get('step')}" for f in rec["findings"])})

    def sft_init(self) -> Path:
        """Where instruction tuning starts: the best continued-pretraining checkpoint, else the original model."""
        slot = self.state.get("sft_init")
        return Path(slot) if slot else Path(self.state["init_model"])

    def current_weights(self, stage: str = "sft") -> tuple[Path, bool]:
        """Where the next round starts: the live training dir if it exists, else a verified slot of the same stage."""
        cur = self.work / ("cur_pre" if stage == "pretrain" else "cur")
        if (cur / "model.pt").is_file():
            return cur, (cur / "optim.pt").is_file() and not self.candidate().get("shard")
        found = self.mgr.restorable()
        if found:
            name, path = found
            meta = read_json(path / "slot_manifest.json", {}) or {}
            if meta.get("stage", "sft") == stage:
                self.log(f"restoring from checkpoint slot {name}")
                return path, (path / "optim.pt").is_file() and not self.candidate().get("shard")
        return (Path(self.state["init_model"]) if stage == "pretrain" else self.sft_init()), False

    def train_rounds(self, *, label: str, n_rounds: int | None, arm: str, lr: float, start_round: int,
                     init: Path | None = None, promote: bool = True, evaluate_every: int | None = None) -> dict:
        """The shared loop of pilots and the main run. Returns a summary. ``promote`` False keeps slots untouched."""
        steps = self.plan_steps()
        retries = 0
        r = start_round
        done = 0
        # a separate process, not a thread: the repository's generators use SIGALRM, which only works in a main thread
        prefetch = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
        nxt = None
        cur = self.work / ("cur" if promote else f"cur_{label}")
        cur_init = init
        last: dict = {}
        while n_rounds is None or done < n_rounds:
            if self.seconds_left() < self.reserve_seconds() + (self.state.get("seconds_per_step") or 1.0) * steps * 1.2 + ROUND_OVERHEAD_S:
                self.event("wall_clock_stop", round=r, seconds_left=round(self.seconds_left()))
                self.log("wall-clock budget reached: stopping before the next round")
                break
            if free_gb(self.work) < self.cfg["min_free_gb_round"]:
                raise Stop(f"only {free_gb(self.work):.1f} GB free in the work directory: stopping before a round that could not be saved")
            data_dir = self.work / f"data_r{r}"
            if nxt is not None and nxt[0] == r:
                nxt[1].result()
            elif not (data_dir / "manifest.json").is_file():
                shutil.rmtree(data_dir, ignore_errors=True)
                self.data_builder(data_dir, D.round_seed(r, self.cfg["seed_base"]), self.work / "tokenizer.json",
                                  D.arm_options(arm))
            nxt = None
            if cur_init is None:
                src, init_optim = self.current_weights() if promote else (self.sft_init(), False)
            else:
                src, init_optim = cur_init, False
            if n_rounds is None or done + 1 < n_rounds:      # build round r+1 while this one trains
                nd = self.work / f"data_r{r + 1}"
                shutil.rmtree(nd, ignore_errors=True)
                nxt = (r + 1, prefetch.submit(self.data_builder, nd, D.round_seed(r + 1, self.cfg["seed_base"]),
                                              self.work / "tokenizer.json", D.arm_options(arm)))
            tmp_out = self.work / f"round_out_{label}"
            self.log(f"[{label}] round {r}: arm {arm}, lr {lr:g}, {steps} steps, from {src.name}")
            rec = self.run_round(r, init=src, arm=arm, lr=lr, out=tmp_out, data_dir=data_dir, steps=steps,
                                 init_optim=init_optim)
            self.log_round(rec)
            if nxt is not None:           # never leave a build running while the round is retried
                nxt[1].result()
            if rec["status"] == "ok":
                shutil.rmtree(data_dir, ignore_errors=True)
            if rec["status"] != "ok":
                retries += 1
                lr = self.handle_failure(label, r, rec, retries, lr, track_lr=promote)
                continue
            retries = 0
            if promote:
                if (self.work / "cur").exists():
                    shutil.rmtree(self.work / "cur")
                shutil.move(str(tmp_out), str(self.work / "cur"))
                cur_dir = self.work / "cur"
            else:
                shutil.rmtree(cur, ignore_errors=True)
                shutil.move(str(tmp_out), str(cur))
                cur_dir = cur
                cur_init = cur
            self.state["global_step"] += rec["steps"]
            self.state["rounds_done"] = r if promote else self.state["rounds_done"]
            if rec["val_loss"] is not None:
                self.state["val_history"].append(rec["val_loss"])
                if self.state["best_val"] is None or rec["val_loss"] < self.state["best_val"]:
                    self.state["best_val"] = rec["val_loss"]
            last = {"round": r, "dir": cur_dir, "val_loss": rec["val_loss"]}
            done += 1
            if promote and (done % self.cfg["save_every_rounds"] == 0
                            or (evaluate_every and done % evaluate_every == 0)):
                meta = {"stage": "sft", "global_step": self.state["global_step"], "round": r, "arm": arm, "lr": lr,
                        "experiment_id": self.state["experiment_id"], "val_loss": rec["val_loss"],
                        "metric": self.state.get("best_metric")}
                self.mgr.save_latest(cur_dir, meta)
                self.maybe_periodic(meta, done)
                self.mgr.enforce_budget()
                self.state["latest"] = meta
            self.save()
            if promote:
                self.maybe_benchmark()
            if evaluate_every and done % evaluate_every == 0 and promote:
                stop = self.select(r)
                if stop:
                    self.event("early_stop", round=r, best=self.stopper.best)
                    self.log("early stopping: the selection metric has not improved")
                    break
            r += 1
        prefetch.shutdown(wait=False, cancel_futures=True)
        last["next_round"] = r
        last["lr"] = lr
        return last

    # ------------------------------------------------------------ selection
    def select(self, r: int) -> bool:
        """Evaluate the latest checkpoint on the selection sets; update best; return True to stop."""
        res = self.evaluator(self.mgr.slot("latest"), self.root / "evaluation" / "during" / f"round_{r:03d}",
                             device=self.state["hardware"]["device"], data_val=self.work / "data_val", log=self.log,
                             sets=("dev", "unseen"), suite=False, speed=False, limit=self.cfg.get("eval_limit"))
        metric = res.get("selection_metric")
        self.state["evals"].append({"round": r, "global_step": self.state["global_step"], "selection_metric": metric,
                                    "dev_clean": res["dev"]["clean"], "unseen": res["unseen"]["points"],
                                    "heldout_loss": (res.get("heldout") or {}).get("val_loss")})
        self.rounds_csv.append({"round": r, "arm": "eval", "selection_metric": metric, "status": "evaluated"})
        improved, stop = self.stopper.update(metric if metric is not None else float("-inf"))
        if improved:
            self.state["best_metric"] = metric
            self.mgr.save_best({"global_step": self.state["global_step"], "round": r, "metric": metric,
                                "experiment_id": self.state["experiment_id"]})
        self.save()
        return stop

    # ---------------------------------------------------------------- pilots
    def phase_pilots(self) -> None:
        if self.done("pilots"):
            return
        cand = self.candidate()
        base_lr = self.cfg["lr_override"] or BASE_LR[cand["optimizer"]]
        if self.cfg["skip_pilots"]:
            arm = self.cfg["arm_override"] or "production"
            self.state.update({"arm": arm, "lr": base_lr})
            self.mark("pilots", skipped=True, arm=arm, lr=base_lr)
            return
        results = []
        arms = list(self.cfg["pilot_arms"])
        init = self.sft_init()
        grid = [(a, base_lr) for a in arms]
        for i, (arm, lr) in enumerate(grid + [(None, None)]):
            if i == len(grid):  # third pilot: the winning arm at a lower learning rate
                ok = [x for x in results if x["metric"] >= 0]
                if not ok:
                    break
                win = max(ok, key=lambda x: (x["metric"], -(x["val_loss"] or 9)))
                arm, lr = win["arm"], base_lr * 0.4
            self.log(f"pilot {arm} @ lr {lr:g}")
            try:
                out = self.train_rounds(label=f"pilot_{arm}_{lr:g}", n_rounds=self.cfg["pilot_rounds"], arm=arm, lr=lr,
                                        start_round=1000 + 10 * i, init=init, promote=False)
            except Stop as exc:
                results.append({"arm": arm, "lr": lr, "metric": -1.0, "failed": str(exc), "val_loss": None})
                write_json(self.root / "logs" / "pilot_results.json", results)
                self.log(f"pilot {arm} @ {lr:g} failed: {exc}")
                continue
            if "dir" not in out:
                results.append({"arm": arm, "lr": lr, "metric": -1.0, "failed": "no round completed", "val_loss": None})
                continue
            ev = self.evaluator(out["dir"], self.root / "evaluation" / "pilots" / f"{arm}_{lr:g}",
                                device=self.state["hardware"]["device"], data_val=self.work / "data_val", log=self.log,
                                sets=("dev", "unseen"), suite=False, speed=False, limit=self.cfg.get("eval_limit"))
            results.append({"arm": arm, "lr": lr, "metric": ev.get("selection_metric") or 0.0,
                            "dev_clean": ev["dev"]["clean"], "unseen": ev["unseen"]["points"],
                            "val_loss": (ev.get("heldout") or {}).get("val_loss")})
            write_json(self.root / "logs" / "pilot_results.json", results)
            shutil.rmtree(out["dir"], ignore_errors=True)
        ok = [x for x in results if x["metric"] >= 0]
        if not ok:
            raise Stop("every pilot failed: see logs/pilot_results.json")
        win = max(ok, key=lambda x: (x["metric"], -(x["val_loss"] or 9)))
        self.state.update({"arm": self.cfg["arm_override"] or win["arm"], "lr": self.cfg["lr_override"] or win["lr"]})
        self.mark("pilots", winner=win, results=results)
        self.log(f"pilot winner: arm {win['arm']} lr {win['lr']:g} (selection metric {win['metric']})")

    # -------------------------------------------------------- continued pretraining
    def bpb_texts(self) -> list[str] | None:
        """Held-out code (packages excluded from the training corpus) for bits per byte; None when no corpus was built."""
        m = read_json(self.work / "data_pre" / "pretrain_manifest.json")
        if not m:
            return None
        return C.holdout_texts(m, max_chars=self.cfg["bpb_max_chars"]) or None

    def phase_corpus(self) -> None:
        if self.done("corpus") or self.cfg["skip_pretrain"]:
            return
        _, tok = self.model_paths()
        out = self.work / "data_pre"
        builder = self.cfg.get("corpus_builder") or C.build_corpus
        self.log(f"preparing the pretraining corpus (<= {self.cfg['pretrain_max_mb']:g} MB) ...")
        manifest = builder(out, tok, max_mb=self.cfg["pretrain_max_mb"], log=self.log)
        write_json(self.root / "dataset" / "pretrain_manifest.json", manifest)
        write_json(self.root / "dataset" / "license_audit.json", {
            "policy": manifest.get("licence_policy"), "packages": manifest.get("packages"),
            "excluded_packages": manifest.get("excluded_packages"), "stdlib_license": manifest["sources"]["stdlib_license"],
            "holdout_packages": manifest.get("holdout_packages")})
        self.mark("corpus", train_tokens=(manifest.get("prepare_info") or {}).get("train_tokens"),
                  dropped_files=manifest["decontamination"]["dropped_files"])

    def pre_slot_meta(self, r: int, lr: float, bpb: float | None) -> dict:
        return {"stage": "pretrain", "global_step": self.state["global_step"], "round": r, "lr": lr, "bpb": bpb,
                "experiment_id": self.state["experiment_id"], "metric": bpb}

    def measure_bpb(self, model_dir: Path) -> float | None:
        texts = self.bpb_texts()
        if not texts:
            return None
        res = evals.bpb_of(model_dir, texts, self.state["hardware"]["device"])
        return res["bits_per_byte"]

    def pretrain_round(self, r: int, *, src: Path, lr: float, steps: int, label: str) -> tuple[dict, float | None]:
        out = self.work / f"round_out_{label}"
        rec = self.run_round(r, init=src, arm="pretrain", lr=lr, out=out, data_dir=self.work / "data_pre", steps=steps,
                             init_optim=False, stage="pretrain")
        bpb = None
        if rec["status"] == "ok":
            bpb = self.measure_bpb(out)
            best = self.state.get("best_bpb")
            if bpb is not None and not (bpb == bpb):                       # NaN
                rec["findings"].append({"kind": "nan_bpb", "severity": "fatal", "step": None, "detail": "bpb is NaN"})
            elif bpb is not None and best is not None and bpb > self.cfg["bpb_degrade"] * best:
                rec["findings"].append({"kind": "bpb_degradation", "severity": "fatal", "step": None,
                                        "detail": f"bits per byte {bpb:.4f} vs best {best:.4f}"})
            rec["status"] = "unstable" if guard.fatal(rec["findings"]) else "ok"
        return rec, bpb

    def phase_pretrain_pilot(self) -> float:
        """Two half-length rounds from the baseline at two learning rates; the lower held-out bits per byte wins."""
        cand = self.candidate()
        base = self.cfg["lr_override"] or PRE_LR[cand["optimizer"]]
        if self.state.get("pre_lr"):
            return self.state["pre_lr"]
        if not self.cfg.get("pretrain_pilot", True) or self.cfg["skip_pilots"] or not self.bpb_texts():
            self.state["pre_lr"] = base
            self.save()
            return base
        steps = max(10, self.plan_steps("pretrain") // 2)
        results = []
        for i, lr in enumerate((base, base * 0.3)):
            label = f"prepilot{i}"
            self.log(f"pretraining pilot at lr {lr:g} ({steps} steps)")
            rec, bpb = self.pretrain_round(2000 + i, src=Path(self.state["init_model"]), lr=lr, steps=steps, label=label)
            self.log_round({**rec, "round": 2000 + i})
            results.append({"lr": lr, "bpb": bpb, "status": rec["status"]})
            shutil.rmtree(self.work / f"round_out_{label}", ignore_errors=True)
        write_json(self.root / "logs" / "pretrain_pilot.json", results)
        ok = [x for x in results if x["status"] == "ok" and x["bpb"] is not None]
        lr = min(ok, key=lambda x: x["bpb"])["lr"] if ok else base * 0.3
        self.state["pre_lr"] = lr
        self.event("pretrain_pilot", results=results, chosen_lr=lr)
        return lr

    def phase_pretrain(self) -> None:
        if self.done("pretrain"):
            return
        init = Path(self.state["init_model"])
        if self.cfg["skip_pretrain"] or not self.done("corpus"):
            self.state["sft_init"] = None
            self.mark("pretrain", skipped=True)
            return
        lr = self.phase_pretrain_pilot()
        steps = self.plan_steps("pretrain")
        total_train = max(0.0, self.cfg["wall_clock_hours"] * 3600 - self.reserve_seconds())
        stop_elapsed = self.cfg["pretrain_fraction"] * total_train
        r = self.state["pre_rounds_done"] + 1
        retries = 0
        stopped_by = "budget"
        while True:
            est = (self.state.get("seconds_per_step") or 1.0) * steps * 1.2 + ROUND_OVERHEAD_S
            if free_gb(self.work) < self.cfg["min_free_gb_round"]:
                raise Stop(f"only {free_gb(self.work):.1f} GB free in the work directory: stopping before a round that could not be saved")
            if self.cfg.get("pretrain_max_rounds") and self.state["pre_rounds_done"] >= self.cfg["pretrain_max_rounds"]:
                stopped_by = "round_limit"
                break
            if self.elapsed_total() + est > stop_elapsed or self.seconds_left() < self.reserve_seconds() + est:
                break
            src, _ = self.current_weights("pretrain")
            self.log(f"[pretrain] round {r}: lr {lr:g}, {steps} steps, from {src.name}")
            rec, bpb = self.pretrain_round(r, src=src, lr=lr, steps=steps, label="pretrain")
            self.log_round(rec)
            if rec["status"] != "ok":
                retries += 1
                lr = self.handle_failure("pretrain", r, rec, retries, lr, track_lr=False)
                self.state["pre_lr"] = lr
                continue
            retries = 0
            cur = self.work / "cur_pre"
            shutil.rmtree(cur, ignore_errors=True)
            shutil.move(str(self.work / "round_out_pretrain"), str(cur))
            self.state["global_step"] += rec["steps"]
            self.state["pre_rounds_done"] = r
            meta = self.pre_slot_meta(r, lr, bpb)
            self.mgr.save_latest(cur, meta)
            self.maybe_periodic(meta, None)
            self.mgr.enforce_budget()
            if bpb is not None:
                improved, stop = self.pre_stopper.update(-bpb)
                self.rounds_csv.append({"round": r, "arm": "pretrain-eval", "val_loss": bpb, "status": "evaluated"})
                if improved:
                    self.state["best_bpb"] = bpb
                    self.mgr.copy_slot("latest", "pretrain_best", meta)
                if stop:
                    stopped_by = "early_stop"
                    self.event("pretrain_early_stop", round=r, best_bpb=self.state["best_bpb"])
                    self.save()
                    break
            else:
                self.mgr.copy_slot("latest", "pretrain_best", meta)
            self.save()
            self.maybe_benchmark()
            r += 1
        usable = self.mgr.usable("pretrain_best")
        # continued pretraining counts only if it measurably helped; otherwise instruction tuning starts from the original
        base_bpb = ((read_json(self.root / "evaluation" / "baseline_results.json", {}) or {}).get("bpb") or {}).get("bits_per_byte")
        helped = bool(usable) and (base_bpb is None or (self.state.get("best_bpb") is not None
                                                          and self.state["best_bpb"] < base_bpb))
        self.state["sft_init"] = str(self.mgr.slot("pretrain_best")) if helped else None
        shutil.rmtree(self.work / "cur_pre", ignore_errors=True)       # live pretraining state is no longer needed
        self.mark("pretrain", rounds=self.state["pre_rounds_done"], best_bpb=self.state.get("best_bpb"),
                  baseline_bpb=base_bpb, used_for_sft=helped, stopped_by=stopped_by)
        self.log(f"pretraining finished: best bits/byte {self.state.get('best_bpb')} (baseline {base_bpb}); "
                 f"instruction tuning starts from {'the pretrained checkpoint' if helped else 'the original model'}")

    # ------------------------------------------------------------------ main
    def phase_main(self) -> None:
        if self.done("main"):
            return
        arm, lr = self.state["arm"], self.state["lr"]
        out = self.train_rounds(label="main", n_rounds=self.cfg["main_max_rounds"], arm=arm, lr=lr, start_round=self.state["rounds_done"] + 1,
                                promote=True, evaluate_every=self.cfg["eval_every_rounds"])
        if self.mgr.usable("latest") and not self.mgr.usable("best"):
            self.select(out["round"] if "round" in out else self.state["rounds_done"])
        self.mark("main", rounds=self.state["rounds_done"], global_step=self.state["global_step"],
                  stopped_by="early_stop" if self.stopper.bad >= self.stopper.patience else "wall_clock_or_limit")

    def phase_final(self) -> None:
        if self.done("final"):
            return
        best = self.mgr.slot("best") if self.mgr.usable("best") else self.mgr.slot("latest")
        if not best.is_dir():
            raise Stop("no checkpoint to evaluate")
        res = self.evaluator(best, self.root / "evaluation" / "trained", device=self.state["hardware"]["device"],
                             data_val=self.work / "data_val", log=self.log, bpb_texts=self.bpb_texts(),
                             limit=self.cfg.get("eval_limit"))
        write_json(self.root / "evaluation" / "trained_results.json", res)
        base = read_json(self.root / "evaluation" / "baseline_results.json")
        cmp = evals.compare(base, res)
        write_json(self.root / "evaluation" / "comparison.json", cmp)
        (self.root / "evaluation" / "comparison.md").write_text(evals.render_comparison(cmp))
        self.mark("final", slot=best.name, selection_metric=res.get("selection_metric"))

    def ensure_work_inputs(self) -> None:
        """A resumed run in a fresh machine has an empty scratch directory. Rebuild what finished phases left there
        (deterministic: same seeds, same hashes), so the remaining phases find their inputs."""
        if self.done("data") and not (self.work / "data_val" / "sft_index.npy").is_file():
            self.log("resume: rebuilding the validation set in the new scratch directory")
            _, tok = self.model_paths()
            D.build_validation(self.work / "data_val", tok, builder=self.data_builder)
        if (self.done("corpus") and not self.done("pretrain")
                and not (self.work / "data_pre" / "train.bin").is_file()):
            self.log("resume: rebuilding the pretraining corpus in the new scratch directory")
            self.state["phases"].pop("corpus")
            self.phase_corpus()
        elif self.done("corpus") and not (self.work / "data_pre" / "pretrain_manifest.json").is_file():
            # pretraining is finished; bits per byte still needs the held-out file list (kept in the output)
            m = read_json(self.root / "dataset" / "pretrain_manifest.json")
            if m:
                write_json(self.work / "data_pre" / "pretrain_manifest.json", m)

    def run_sanity_only(self) -> bool:
        """Environment + sanity check only (a few minutes). Writes reports/sanity_report.md. Returns True if it passed."""
        self.start_clock()
        try:
            self.phase_environment()
            self.phase_sanity()
            return True
        except Stop as exc:
            self.state["stopped"] = str(exc)
            self.event("stopped", reason=str(exc))
            self.log(f"SANITY CHECK FAILED: {exc}")
            reports = read_json(self.root / "logs" / "sanity_report.json", []) or []
            diagnostics.write_sanity_report(self.root, self.state.get("hardware"), reports, self.cfg["wall_clock_hours"])
            diagnostics.write_failure_report(self.root, self.state, str(exc))
            return False
        except Exception as exc:  # noqa: BLE001
            self.crash(exc)
            return False
        finally:
            self.close_clock()

    def crash(self, exc: BaseException) -> None:
        import traceback

        text = "".join(traceback.format_exception(exc))
        self.state["stopped"] = f"unexpected error: {exc!r}"
        self.event("crashed", error=repr(exc)[:300])
        diagnostics.write_failure_report(self.root, self.state, self.state["stopped"], text)
        self.log("UNEXPECTED ERROR (details in reports/run_stopped.md): " + repr(exc)[:300])

    def execute(self) -> dict:
        self.start_clock()
        try:
            self.phase_environment()
            self.ensure_work_inputs()
            self.phase_sanity()        # the cheap gate first: nothing expensive runs before the sanity check passed
            self.phase_data()
            self.phase_corpus()        # before the baseline: the held-out code for bits per byte comes from its manifest
            self.phase_baseline()
            self.phase_pretrain()
            self.phase_pilots()
            self.phase_main()
            self.phase_final()
        except Stop as exc:
            self.state["stopped"] = str(exc)
            self.event("stopped", reason=str(exc))
            diagnostics.write_failure_report(self.root, self.state, str(exc))
            self.log(f"STOPPED: {exc}")
        except Exception as exc:  # noqa: BLE001 - a crash must leave a report and the verified checkpoints, not a traceback only
            self.crash(exc)
        finally:
            self.close_clock()
        return self.state
