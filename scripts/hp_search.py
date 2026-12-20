"""Multi-fidelity Bayesian hyperparameter search (Optuna TPE + successive halving).

    python -m scripts.hp_search --base-config configs/wsd/dn24_s16.yaml --study-dir models/hpsearch/dn24_s16 --trials 24

Each trial is a short warmup-stable-decay run of the base config with sampled
hyperparameters:
  1. stable phase in segments up to each rung (default epochs 4, 8, 12). The
     LR is constant, so a segment is just `--epochs <rung> --resume`: nothing
     already trained changes when a trial is extended. After each segment the
     per-epoch validation exact match (2k human subset, greedy) is reported to
     the pruner, which stops trials that trail the others at the same rung;
  2. survivors decay the LR to zero over `--decay` epochs (a branch from the
     stable run's last.pt), so the trial ends as a finished model of budget
     rung_max + decay epochs;
  3. objective: exact match on the FULL human validation split
     (scripts/wsd_study.py eval). The test split is never used.

Searched: peak LR, decoder/encoder dropout, label smoothing, weight decay, and
the two data-mixture weights that matter most (synthetic MathWriting, CROHME);
the classifier encoder's LR multiplier when that encoder is used. Batch shape,
warmup, grad clipping and architecture stay fixed (see the README of the
search folder written at the end).

Resumable: the study lives in <study-dir>/study.db and each trial's folder is
named by a hash of its parameters, so rerunning after a crash re-queues an
interrupted trial and its run continues from last.pt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import optuna
import yaml

PY = sys.executable


def suggest(trial: optuna.Trial, cfg: dict) -> dict:
    """Sample one configuration; returns the flat parameter dict."""
    p = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1.5e-3, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.15),
        "weight_decay": trial.suggest_float("weight_decay", 1e-3, 0.1, log=True),
        "w_mathwriting_synthetic": trial.suggest_float("w_mathwriting_synthetic", 0.1, 1.0),
        "w_crohme": trial.suggest_float("w_crohme", 1.0, 5.0),
    }
    if cfg["model"].get("encoder_type") == "densenet":
        p["densenet_dropout"] = trial.suggest_float("densenet_dropout", 0.0, 0.3)
    else:
        p["trunk_lr_multiplier"] = trial.suggest_float("trunk_lr_multiplier", 0.25, 1.0)
    return p


def baseline(cfg: dict) -> dict:
    """The base config's own values, queued as trial 0 for reference."""
    p = {
        "learning_rate": cfg["training"]["learning_rate"],
        "dropout": cfg["model"]["dropout"],
        "label_smoothing": cfg["training"]["label_smoothing"],
        "weight_decay": cfg["training"]["weight_decay"],
        "w_mathwriting_synthetic": cfg["data"]["source_weights"]["mathwriting_synthetic"],
        "w_crohme": cfg["data"]["source_weights"]["crohme"],
    }
    if cfg["model"].get("encoder_type") == "densenet":
        p["densenet_dropout"] = cfg["model"].get("densenet_dropout", 0.2)
    else:
        p["trunk_lr_multiplier"] = cfg["encoder"]["trunk_lr_multiplier"]
    return p


def apply(cfg: dict, p: dict, run_dir: Path) -> dict:
    c = json.loads(json.dumps(cfg))  # deep copy
    c["training"]["learning_rate"] = p["learning_rate"]
    c["training"]["label_smoothing"] = p["label_smoothing"]
    c["training"]["weight_decay"] = p["weight_decay"]
    c["model"]["dropout"] = p["dropout"]
    c["data"]["source_weights"]["mathwriting_synthetic"] = p["w_mathwriting_synthetic"]
    c["data"]["source_weights"]["crohme"] = p["w_crohme"]
    if "densenet_dropout" in p:
        c["model"]["densenet_dropout"] = p["densenet_dropout"]
    if "trunk_lr_multiplier" in p:
        c["encoder"]["trunk_lr_multiplier"] = p["trunk_lr_multiplier"]
    c["training"]["schedule"] = "wsd"
    c["training"]["checkpoint_every"] = None  # branches start from the stable run's last.pt
    c["training"]["early_stopping_patience"] = None
    c["output"]["run_dir"] = str(run_dir / "stable")
    return c


def run(args: list[str], log: Path) -> None:
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"=== {time.strftime('%Y-%m-%dT%H:%M:%S')}  {' '.join(args)}\n")
        f.flush()
        code = subprocess.run([PY, *args], stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f"exit code {code}: {' '.join(args)} (see {log})")


def history(run_dir: Path) -> list[dict]:
    h = run_dir / "history.json"
    return json.loads(h.read_text()) if h.exists() else []


def make_objective(
    base_cfg: dict,
    study_dir: Path,
    rungs: list[int],
    decay: int,
    smoke: list[str] | None = None,
    eval_smoke: list[str] | None = None,
):
    smoke, eval_smoke = smoke or [], eval_smoke or []

    def objective(trial: optuna.Trial) -> float:
        p = suggest(trial, base_cfg)
        key = hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:10]
        tdir = study_dir / f"trial_{key}"
        tdir.mkdir(parents=True, exist_ok=True)
        trial.set_user_attr("dir", str(tdir))
        cfg_path = tdir / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(apply(base_cfg, p, tdir)))
        (tdir / "params.json").write_text(json.dumps(p, indent=2))
        log = tdir / "console.log"
        stable = tdir / "stable"

        for rung in rungs:
            done = len(history(stable))
            if done < rung:
                resume = ["--resume"] if (stable / "last.pt").exists() else []
                run(
                    [
                        "-m",
                        "src.training.train_im2latex",
                        "--config",
                        str(cfg_path),
                        "--epochs",
                        str(rung),
                        *resume,
                        *smoke,
                    ],
                    log,
                )
            h = history(stable)
            for row in h[:rung]:  # (re)report every epoch so a resumed trial's curve is complete
                trial.report(row["val_exact_match"], row["epoch"])
            if trial.should_prune():
                (stable / "last.pt").unlink(missing_ok=True)
                raise optuna.TrialPruned(f"pruned after epoch {rung}: val_exact={h[rung - 1]['val_exact_match']:.4f}")

        final = tdir / f"T{rungs[-1] + decay:03d}"
        if not (final / "summary.json").exists():
            if (final / "last.pt").exists():
                run(
                    [
                        "-m",
                        "src.training.train_im2latex",
                        "--config",
                        str(cfg_path),
                        "--resume",
                        "--run-dir",
                        str(final),
                        *smoke,
                    ],
                    log,
                )
            else:
                run(
                    [
                        "-m",
                        "src.training.train_im2latex",
                        "--config",
                        str(cfg_path),
                        "--branch-from",
                        str(stable / "last.pt"),
                        "--decay-epochs",
                        str(decay),
                        "--run-dir",
                        str(final),
                        *smoke,
                    ],
                    log,
                )
        run(["-m", "scripts.wsd_study", "eval", str(final), "--device", "cuda", *eval_smoke], log)
        ev = json.loads((final / "study_eval.json").read_text())
        for k, v in (
            ("val_mathwriting", ev["val"]["mathwriting_human"]["exact"]),
            ("val_crohme", ev["val"]["crohme"]["exact"]),
            ("train_mathwriting", ev["train"]["mathwriting_human"]["exact"]),
            ("val_loss", ev["val"]["human"]["loss"]),
        ):
            trial.set_user_attr(k, v)
        # Space: keep the finished model, drop optimizer-state checkpoints.
        (stable / "last.pt").unlink(missing_ok=True)
        (final / "last.pt").unlink(missing_ok=True)
        return ev["val"]["human"]["exact"]

    return objective


def write_summary(study: optuna.Study, study_dir: Path) -> None:
    rows = []
    for t in study.trials:
        rows.append(
            {
                "number": t.number,
                "state": t.state.name,
                "value": t.value,
                "params": t.params,
                "last_step": max(t.intermediate_values) if t.intermediate_values else None,
                "last_intermediate": t.intermediate_values[max(t.intermediate_values)]
                if t.intermediate_values
                else None,
                **t.user_attrs,
            }
        )
    (study_dir / "trials.json").write_text(json.dumps(rows, indent=2))
    done = [r for r in rows if r["state"] == "COMPLETE"]
    lines = [
        "| # | val exact (full) | lr | dropout | enc dropout / trunk lr | label smooth | weight decay "
        "| w MW synth | w CROHME | train MW | val loss |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(done, key=lambda r: -r["value"]):
        p = r["params"]
        enc = p.get("densenet_dropout", p.get("trunk_lr_multiplier"))
        lines.append(
            f"| {r['number']} | {r['value']:.2%} | {p['learning_rate']:.2e} | {p['dropout']:.3f} | {enc:.3f} | "
            f"{p['label_smoothing']:.3f} | {p['weight_decay']:.2e} | {p['w_mathwriting_synthetic']:.2f} | "
            f"{p['w_crohme']:.2f} | {r.get('train_mathwriting', float('nan')):.1%} | "
            f"{r.get('val_loss', float('nan')):.4f} |"
        )
    pruned = sum(r["state"] == "PRUNED" for r in rows)
    lines.append(f"\n{len(done)} complete, {pruned} pruned, {len(rows) - len(done) - pruned} other.")
    try:
        imp = optuna.importance.get_param_importances(study)
        lines.append(
            "\nParameter importance (fANOVA over complete trials): " + ", ".join(f"{k} {v:.2f}" for k, v in imp.items())
        )
    except Exception as e:  # too few complete trials
        lines.append(f"\n(parameter importance unavailable: {e})")
    (study_dir / "trials.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-config", required=True)
    ap.add_argument("--study-dir", required=True)
    ap.add_argument("--trials", type=int, default=24, help="total trials in the study (including finished ones)")
    ap.add_argument(
        "--rungs", type=int, nargs="+", default=[4, 8, 12], help="stable-phase epochs at which to report/prune"
    )
    ap.add_argument("--decay", type=int, default=3, help="decay epochs for trials that reach the last rung")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--smoke", action="store_true", help="tiny data everywhere: tests the pipeline, results meaningless"
    )
    args = ap.parse_args()
    smoke = ["--max-train", "2000", "--max-val", "64"] if args.smoke else []
    eval_smoke = ["--val-samples", "64", "--train-samples", "64"] if args.smoke else []

    base_cfg = yaml.safe_load(open(args.base_config))
    study_dir = Path(args.study_dir)
    study_dir.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name="im2latex",
        storage=f"sqlite:///{(study_dir / 'study.db').as_posix()}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed, multivariate=True, n_startup_trials=8),
        pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=args.rungs[0], reduction_factor=2),
    )
    # A trial left RUNNING by a crash: mark it failed and queue its parameters again
    # (same folder, so its run resumes from last.pt).
    for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study._storage.set_trial_user_attr(t._trial_id, "interrupted", True)
        study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
        study.enqueue_trial(t.params, skip_if_exists=False)
    if not study.trials:
        study.enqueue_trial(baseline(base_cfg))
    (study_dir / "search_space.json").write_text(
        json.dumps(
            {
                "base_config": args.base_config,
                "rungs": args.rungs,
                "decay": args.decay,
                "trials": args.trials,
                "sampler": "TPE (multivariate, 8 random startup trials)",
                "pruner": "successive halving, reduction 2",
                "objective": "full human validation exact match after decay (greedy)",
            },
            indent=2,
        )
    )

    objective = make_objective(base_cfg, study_dir, args.rungs, args.decay, smoke, eval_smoke)
    finished = lambda: sum(
        t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials
    )
    while finished() < args.trials:
        study.optimize(objective, n_trials=1, catch=(RuntimeError,))
        write_summary(study, study_dir)
        failed = [
            t for t in study.trials if t.state == optuna.trial.TrialState.FAIL and not t.user_attrs.get("interrupted")
        ]
        if len(failed) >= 3:
            raise SystemExit(f"{len(failed)} trials failed; stopping (see trial console.log files)")
    write_summary(study, study_dir)
    best = study.best_trial
    (study_dir / "best.json").write_text(
        json.dumps({"number": best.number, "value": best.value, "params": best.params, **best.user_attrs}, indent=2)
    )
    print(f"best trial {best.number}: val exact {best.value:.2%}  {best.params}")


if __name__ == "__main__":
    main()
