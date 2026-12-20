"""Evaluate and compare warmup-stable-decay branches (one model per epoch budget).

    python -m scripts.wsd_study eval models/im2latex_wsd/T020 models/im2latex_wsd/T040 --device cuda
    python -m scripts.wsd_study report models/im2latex_wsd --out experiments/wsd_epoch_study

`eval` scores each run's model.pt the same way as validation (greedy
decoding, no augmentation, eval mode) on:
  - the FULL human validation split (MathWriting valid + CROHME 2013, ~16k),
    not the 2,000-sample per-epoch subset, so budgets can be told apart;
  - a fixed 1,000-sample subset of each training source (as
    scripts/train_accuracy.py), to measure how well the model fits its own
    training data.
Results go to <run_dir>/study_eval.json. The test split is never touched.

`report` collects every T*/study_eval.json under a study folder into a table
and plots (val vs train exact, val loss vs train loss, per-epoch curves of
the trunk and each decay branch) and applies the selection rule.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.expression_dataset import BucketBatchSampler, ExpressionDataset, collate, load_manifest
from src.data.latex_tokenizer import PAD, TOKEN_TO_ID
from src.recognition.transformer_engine import TransformerRecognizer
from src.training.train_classifier import resolve_device
from src.training.train_im2latex import evaluate

TRAIN_SOURCES = ["mathwriting_human", "crohme", "mathwriting_synthetic", "hasy_synth"]
VAL_SOURCES = ["mathwriting_human", "crohme"]


def _key(r: dict) -> str:
    return r["source"] + (f"_{r['subsource']}" if r.get("subsource") else "")


def _score(model, vocab, recs, root, device, crit) -> dict:
    ds = ExpressionDataset(recs, root, augment=False, cache=False, vocab=vocab)
    dl = DataLoader(
        ds,
        batch_sampler=BucketBatchSampler(ds.sizes(), 64, max_pixels=500_000, seed=0),
        collate_fn=collate,
        num_workers=4,
        persistent_workers=False,
    )
    m = evaluate(model, dl, device, crit, vocab)
    return {"n": len(recs), "exact": m["val_exact_match"], "loss": m["val_loss"]}


def cmd_eval(args) -> None:
    device = resolve_device(args.device)
    root, manifest = Path(args.root), Path(args.manifest)
    crit = torch.nn.CrossEntropyLoss(ignore_index=TOKEN_TO_ID[PAD])
    train_groups: dict[str, list[dict]] = {}
    for r in load_manifest(manifest, ["train"]):
        if len(r["tokens"]) <= args.max_tokens:
            train_groups.setdefault(_key(r), []).append(r)
    val_groups: dict[str, list[dict]] = {}
    for r in load_manifest(manifest, ["val"]):
        val_groups.setdefault(_key(r), []).append(r)

    for run_dir in map(Path, args.run_dirs):
        out = run_dir / "study_eval.json"
        if out.exists() and not args.force:
            print(f"{run_dir}: already evaluated ({out}); --force to redo", flush=True)
            continue
        t0 = time.time()
        rec = TransformerRecognizer.load(run_dir, device=device)
        model, vocab = rec.model.to(device).eval(), rec.vocab
        result = {"run_dir": str(run_dir), "val": {}, "train": {}}
        for name in VAL_SOURCES:
            recs = val_groups[name]
            if args.val_samples:  # smoke tests only: a subset is not comparable with full-split results
                recs = random.Random(2).sample(recs, min(args.val_samples, len(recs)))
            result["val"][name] = _score(model, vocab, recs, root, device, crit)
        for name in TRAIN_SOURCES:
            recs = random.Random(1).sample(train_groups[name], min(args.train_samples, len(train_groups[name])))
            result["train"][name] = _score(model, vocab, recs, root, device, crit)
        n = sum(result["val"][s]["n"] for s in VAL_SOURCES)
        result["val"]["human"] = {
            "n": n,
            "exact": sum(result["val"][s]["exact"] * result["val"][s]["n"] for s in VAL_SOURCES) / n,
            # token-weighted losses aren't recoverable from per-source means; sample-weight them
            "loss": sum(result["val"][s]["loss"] * result["val"][s]["n"] for s in VAL_SOURCES) / n,
        }
        result["seconds"] = time.time() - t0
        out.write_text(json.dumps(result, indent=2))
        v, t = result["val"]["human"], result["train"]
        print(
            f"{run_dir}: val_human exact={v['exact']:.2%} loss={v['loss']:.4f} | train "
            + " ".join(f"{s}={t[s]['exact']:.1%}" for s in TRAIN_SOURCES)
            + f"  ({result['seconds']:.0f}s)",
            flush=True,
        )


def _budget(run_dir: Path) -> int:
    return json.loads((run_dir / "summary.json").read_text())["epochs_run"]


def cmd_report(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    study = Path(args.study_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted(study.glob("T*")):
        if not (d / "study_eval.json").exists():
            continue
        ev = json.loads((d / "study_eval.json").read_text())
        hist = json.loads((d / "history.json").read_text())
        rows.append(
            {
                "budget": _budget(d),
                "run_dir": str(d),
                "val_exact": ev["val"]["human"]["exact"],
                "val_loss": ev["val"]["human"]["loss"],
                "val_mw": ev["val"]["mathwriting_human"]["exact"],
                "val_crohme": ev["val"]["crohme"]["exact"],
                "train_mw": ev["train"]["mathwriting_human"]["exact"],
                "train_crohme": ev["train"]["crohme"]["exact"],
                "train_mw_loss": ev["train"]["mathwriting_human"]["loss"],
                "train_mw_syn": ev["train"]["mathwriting_synthetic"]["exact"],
                "train_hasy": ev["train"]["hasy_synth"]["exact"],
                "n_val": ev["val"]["human"]["n"],
                "hours": sum(r["epoch_seconds"] for r in hist) / 3600,
            }
        )
    rows.sort(key=lambda r: r["budget"])
    if not rows:
        raise SystemExit(f"no evaluated branches under {study}")

    # Selection: best full-val exact; then the SMALLEST budget within one standard
    # error of it (one-standard-error rule) -- more epochs must earn their cost.
    best = max(rows, key=lambda r: r["val_exact"])
    se = math.sqrt(best["val_exact"] * (1 - best["val_exact"]) / best["n_val"])
    chosen = min((r for r in rows if r["val_exact"] >= best["val_exact"] - se), key=lambda r: r["budget"])
    for r in rows:
        r["gap_mw"] = r["train_mw"] - r["val_mw"]

    lines = [
        "| epochs | val exact (human, full) | val loss | train exact MW human | gap (train-val, MW) "
        "| train exact CROHME | train exact MW synth | train exact HASY |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        mark = " **<- chosen**" if r is chosen else (" (best)" if r is best else "")
        lines.append(
            f"| {r['budget']}{mark} | {r['val_exact']:.2%} | {r['val_loss']:.4f} | {r['train_mw']:.1%} | "
            f"{r['gap_mw'] * 100:+.1f} pts | {r['train_crohme']:.1%} | {r['train_mw_syn']:.1%} | "
            f"{r['train_hasy']:.1%} |"
        )
    summary = {
        "rows": rows,
        "best_budget": best["budget"],
        "chosen_budget": chosen["budget"],
        "one_se": se,
        "rule": "smallest epoch budget whose full-val exact match is within one standard error of the best",
    }
    (out / "study_summary.json").write_text(json.dumps(summary, indent=2))
    (out / "study_table.md").write_text(
        "\n".join(lines) + f"\n\nOne standard error at the best budget: {se:.2%}. "
        f"Chosen: {chosen['budget']} epochs (best: {best['budget']}).\n"
    )
    print("\n".join(lines))
    print(f"best={best['budget']}  chosen={chosen['budget']}  1SE={se:.2%}")

    b = [r["budget"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax = axes[0]
    ax.plot(b, [100 * r["val_exact"] for r in rows], "o-", label="val exact (human, full)")
    ax.plot(b, [100 * r["train_mw"] for r in rows], "s--", label="train exact (MathWriting human)")
    ax.plot(b, [100 * r["train_crohme"] for r in rows], "^--", label="train exact (CROHME)")
    ax.axvline(chosen["budget"], color="k", ls=":", lw=1)
    ax.set(title="Exact match vs epoch budget (end of each decay)", xlabel="epoch budget", ylabel="%")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    ax = axes[1]
    ax.plot(b, [r["val_loss"] for r in rows], "o-", label="val loss (human, no smoothing)")
    ax.plot(b, [r["train_mw_loss"] for r in rows], "s--", label="train loss (MW human, eval mode)")
    ax.axvline(chosen["budget"], color="k", ls=":", lw=1)
    ax.set(title="Loss vs epoch budget (same metric for train and val)", xlabel="epoch budget", ylabel="cross-entropy")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    ax = axes[2]
    trunk = study / "trunk" / "history.json"
    if trunk.exists():
        th = json.loads(trunk.read_text())
        ax.plot(
            [r["epoch"] for r in th],
            [100 * r["val_exact_match"] for r in th],
            color="#9aa0a6",
            label="trunk (constant LR)",
        )
    for r in rows:
        h = [x for x in json.loads((Path(r["run_dir"]) / "history.json").read_text()) if x.get("phase") == "decay"]
        ax.plot(
            [x["epoch"] for x in h], [100 * x["val_exact_match"] for x in h], "-", lw=2, label=f"decay -> {r['budget']}"
        )
    ax.set(title="Per-epoch val exact (2k subset, greedy)", xlabel="epoch", ylabel="%")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "study_curves.png", dpi=130)
    print("saved", out / "study_curves.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("run_dirs", nargs="+")
    e.add_argument("--manifest", default="data/processed/expressions/manifest_v2.jsonl")
    e.add_argument("--root", default="data/processed/expressions")
    e.add_argument("--train-samples", type=int, default=1000)
    e.add_argument("--val-samples", type=int, help="smoke tests only: cap each validation source")
    e.add_argument("--max-tokens", type=int, default=150)
    e.add_argument("--device", default="auto")
    e.add_argument("--force", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("study_dir")
    r.add_argument("--out", required=True)
    args = p.parse_args()
    cmd_eval(args) if args.cmd == "eval" else cmd_report(args)


if __name__ == "__main__":
    main()
