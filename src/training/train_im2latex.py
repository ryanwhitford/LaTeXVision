"""Train the image-to-LaTeX transformer on the combined expression dataset.

    python -m src.training.train_im2latex
    python -m src.training.train_im2latex --epochs 1 --max-train 500   # smoke test
    python -m src.training.train_im2latex --resume   # continue run_dir's run

Warmup-stable-decay (`training.schedule: wsd`): the trunk run trains at a
constant LR after warmup and keeps a full checkpoint every
`training.checkpoint_every` epochs. A branch then decays the LR to zero from
one of those checkpoints, giving the model for a total budget of
checkpoint epoch + decay epochs, without retraining from scratch:

    python -m src.training.train_im2latex --config configs/im2latex_wsd.yaml
    python -m src.training.train_im2latex --config configs/im2latex_wsd.yaml \\
        --branch-from models/im2latex_wsd/trunk/ckpt_epoch024.pt --decay-epochs 6 \\
        --run-dir models/im2latex_wsd/T030

Model selection uses validation exact match (greedy decoding), never the
test split -- the test split belongs to src/evaluation/expression_benchmark.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import shutil
import time
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.data.expression_dataset import BucketBatchSampler, ExpressionDataset, collate, load_manifest
from src.data.latex_tokenizer import LEGACY, PAD, TOKEN_TO_ID, Vocab
from src.models.im2latex import build_model
from src.training.train_classifier import resolve_device

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/im2latex.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--run-dir")
    parser.add_argument("--max-train", type=int, help="cap training samples (smoke test)")
    parser.add_argument("--max-val", type=int, help="cap validation samples (smoke test)")
    parser.add_argument("--resume", action="store_true", help="continue the run in run_dir instead of starting over")
    parser.add_argument("--branch-from", type=Path, help="wsd: a trunk checkpoint (ckpt_epochNNN.pt) to decay from")
    parser.add_argument("--decay-epochs", type=int, help="wsd: epochs over which a branch decays the LR to zero")
    return parser.parse_args()


def lr_multiplier(
    step: int,
    kind: str,
    warmup_steps: int,
    total_steps: int = 0,
    decay_start: int | None = None,
    decay_steps: int | None = None,
) -> float:
    """LR multiplier after `step` optimizer steps.

    cosine: linear warmup, then cosine decay to 0 at total_steps (v1-v3).
    wsd: linear warmup, then constant -- the stable phase. A branch sets
    decay_start/decay_steps: from decay_start the multiplier falls as
    1 - sqrt(progress) to 0 over decay_steps (the "1-sqrt" cooldown of
    Hagele et al. 2024, which matched cosine at a ~20% cooldown).
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if kind == "cosine":
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    if kind == "wsd":
        if decay_start is None or step < decay_start:
            return 1.0
        progress = (step - decay_start) / max(1, decay_steps or 1)
        return max(0.0, 1.0 - math.sqrt(min(progress, 1.0)))
    raise ValueError(f"unknown training.schedule {kind!r} (expected 'cosine' or 'wsd')")


_EPOCH_LINE = re.compile(r"epoch (\d+)\s+train_loss=([\d.]+)\s+val_loss=([\d.]+)\s+val_exact=([\d.]+)\s+\((\d+)s\)")


def history_from_log(log_path: Path) -> list[dict]:
    """Rebuild per-epoch history from train.log, for runs that predate
    last.pt (their optimizer state was never saved, only model.pt)."""
    rows = {}
    for m in _EPOCH_LINE.finditer(log_path.read_text() if log_path.exists() else ""):
        epoch, train_loss, val_loss, val_exact, secs = m.groups()
        rows[int(epoch)] = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_exact_match": float(val_exact),
            "epoch_seconds": float(secs),
        }
    return [rows[e] for e in sorted(rows)]


@torch.no_grad()
def evaluate(model, loader, device, criterion, vocab: Vocab = LEGACY) -> dict:
    model.eval()
    total_loss, n_tokens, exact, n = 0.0, 0, 0, 0
    for b, (images, mask, tgt_in, tgt_out) in enumerate(loader):
        if device.type == "mps" and b % 5 == 0:
            torch.mps.empty_cache()  # greedy decoding visits every prefix length
        images, mask, tgt_in, tgt_out = images.to(device), mask.to(device), tgt_in.to(device), tgt_out.to(device)
        logits = model(images, mask, tgt_in)
        non_pad = (tgt_out != TOKEN_TO_ID[PAD]).sum().item()
        total_loss += criterion(logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1)).item() * non_pad
        n_tokens += non_pad
        # A prediction longer than its target can't be an exact match, so
        # decoding past the longest target (+<eos>, +1) changes no score --
        # it only costs time, most of all early on, before the model has
        # learned to emit <eos> and would run every sample to max_len.
        longest = int((tgt_out != TOKEN_TO_ID[PAD]).sum(1).max()) + 2
        for pred, gold in zip(model.greedy_decode(images, mask, max_len=longest), tgt_out.tolist()):
            exact += vocab.decode(pred) == vocab.decode(gold)
            n += 1
    return {"val_loss": total_loss / max(n_tokens, 1), "val_exact_match": exact / max(n, 1)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.run_dir:
        cfg["output"]["run_dir"] = args.run_dir
    tcfg = cfg["training"]
    schedule = tcfg.get("schedule", "cosine")
    if (args.branch_from is None) != (args.decay_epochs is None):
        raise ValueError("--branch-from and --decay-epochs go together")
    if args.branch_from is not None:
        if schedule != "wsd":
            raise ValueError("--branch-from needs training.schedule: wsd")
        if args.resume:
            raise ValueError("to continue an interrupted branch, rerun with --resume and its --run-dir only")
        if not args.run_dir:
            raise ValueError("a branch needs its own --run-dir (never the trunk's)")
        tcfg["branch"] = {"from": str(args.branch_from), "decay_epochs": args.decay_epochs}

    random.seed(tcfg["seed"])
    torch.manual_seed(tcfg["seed"])
    device = resolve_device(tcfg["device"])

    dcfg = cfg["data"]
    root = Path(dcfg["root"])
    manifest = Path(dcfg["manifest"])
    vocab = Vocab.load(dcfg["vocab"]) if dcfg.get("vocab") else LEGACY
    train_records = load_manifest(manifest, ["train"], dcfg["train_sources"])
    val_records = load_manifest(manifest, ["val"], dcfg["val_sources"])
    # <bos> + tokens + <eos> must fit the decoder's positional table. Drop
    # over-long TRAINING samples (v1: 14 of ~50k; v2 caps training length
    # lower than max_len to bound memory); never drop evaluation samples --
    # if one didn't fit, the model would be silently truncated on it, so
    # fail loudly instead.
    max_len = cfg["model"]["max_len"]
    max_train_tokens = dcfg.get("max_train_tokens", max_len - 2)
    too_long = [r for r in train_records if len(r["tokens"]) > max_train_tokens]
    train_records = [r for r in train_records if len(r["tokens"]) <= max_train_tokens]
    logger.info("dropped %d training samples longer than %d tokens", len(too_long), max_train_tokens)
    eval_max = max(len(r["tokens"]) + 2 for r in load_manifest(manifest, ["val", "test"]))
    if eval_max > max_len:
        raise ValueError(f"an evaluation sample needs {eval_max} positions > max_len={max_len}")
    random.Random(tcfg["seed"]).shuffle(train_records)
    if args.max_train:
        train_records = train_records[: args.max_train]
    # A fixed random subset keeps per-epoch validation affordable when the
    # (human-only) validation split is large; same subset every epoch.
    if dcfg.get("val_max_samples") and len(val_records) > dcfg["val_max_samples"]:
        val_records = random.Random(0).sample(val_records, dcfg["val_max_samples"])
    if args.max_val:
        val_records = val_records[: args.max_val]
    logger.info("train=%d val=%d vocab=%d device=%s", len(train_records), len(val_records), len(vocab), device)

    bs = dcfg["batch_size"]
    train_ds = ExpressionDataset(
        train_records, root, augment=dcfg["augment"], cache=dcfg.get("cache", True), vocab=vocab
    )
    val_ds = ExpressionDataset(val_records, root, vocab=vocab)
    logger.info("reading image sizes (and, for v1 manifests, preloading + normalizing)...")
    max_px = dcfg["max_pixels_per_batch"]
    max_attn = dcfg.get("max_attention_per_batch")
    source_weights = dcfg.get("source_weights")
    weights = None
    if source_weights:
        key = lambda r: r["source"] + (f"_{r['subsource']}" if r.get("subsource") else "")
        weights = [float(source_weights.get(key(r), 1.0)) for r in train_records]
    # Background workers decode + augment images while the GPU trains. Off
    # (0) by default: on the Mac, MPS was the bottleneck, not loading.
    workers = int(dcfg.get("num_workers", 0))
    loader_kw = {"num_workers": workers, "pin_memory": device.type == "cuda"}
    if workers:
        loader_kw["persistent_workers"] = True
    train_loader = DataLoader(
        train_ds,
        batch_sampler=BucketBatchSampler(
            train_ds.sizes(),
            bs,
            max_pixels=max_px,
            seed=tcfg["seed"],
            weights=weights,
            samples_per_epoch=dcfg.get("samples_per_epoch"),
            max_attention=max_attn,
        ),
        collate_fn=collate,
        **loader_kw,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=BucketBatchSampler(val_ds.sizes(), 64, max_pixels=max_px, seed=0, max_attention=max_attn),
        collate_fn=collate,
        **loader_kw,
    )

    model_cfg = {**cfg["model"], "vocab_size": len(vocab)}
    model = build_model(
        {**model_cfg, "freeze_trunk_batchnorm": cfg["encoder"]["freeze_batchnorm"]},
        Path(cfg["encoder"]["classifier_run"]),
    ).to(device)
    logger.info("model parameters: %d", sum(p.numel() for p in model.parameters()))
    trunk_params = list(model.trunk.parameters())
    trunk_ids = {id(p) for p in trunk_params}
    other_params = [p for p in model.parameters() if id(p) not in trunk_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": tcfg["learning_rate"] * cfg["encoder"]["trunk_lr_multiplier"]},
            {"params": other_params, "lr": tcfg["learning_rate"]},
        ],
        weight_decay=tcfg["weight_decay"],
    )
    total_steps = tcfg["epochs"] * len(train_loader)
    # Filled in by a wsd branch (fresh or resumed) once the trunk's step count is known.
    decay = {"start": None, "steps": None}

    def lr_lambda(step: int) -> float:
        return lr_multiplier(step, schedule, tcfg["warmup_steps"], total_steps, decay["start"], decay["steps"])

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(ignore_index=TOKEN_TO_ID[PAD], label_smoothing=tcfg["label_smoothing"])
    eval_criterion = nn.CrossEntropyLoss(ignore_index=TOKEN_TO_ID[PAD])
    # Mixed precision (fp16 autocast + loss scaling) on CUDA only: tensor
    # cores (RTX 20xx and later) roughly double throughput and halve
    # activation memory. Evaluation stays in fp32, so scores are comparable.
    amp = bool(tcfg.get("amp", False)) and device.type == "cuda"
    if tcfg.get("amp") and not amp:
        logger.warning("training.amp is set but device is %s: training in fp32", device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    run_dir = Path(cfg["output"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "model_config.json").write_text(
        json.dumps({**model_cfg, "freeze_trunk_batchnorm": cfg["encoder"]["freeze_batchnorm"]}, indent=2)
    )
    vocab.save(run_dir / "vocab.json")  # the checkpoint decodes with exactly this vocabulary
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    history, best, stale, start_epoch = [], -1.0, 0, 1
    end_epoch = tcfg["epochs"]
    # A wsd branch: {"from", "from_epoch", "decay_start", "decay_steps", "end_epoch"}. Saved in
    # last.pt, so --resume of an interrupted branch rebuilds the same decay.
    branch = None

    def load_full_state(path: Path) -> dict:
        state = torch.load(path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        return state

    if args.branch_from is not None:
        state = load_full_state(args.branch_from)
        if state.get("branch"):
            raise ValueError(f"{args.branch_from} is itself a decay branch; branch from a trunk checkpoint")
        history = state["history"]
        from_epoch = history[-1]["epoch"]
        branch = {
            "from": str(args.branch_from),
            "from_epoch": from_epoch,
            "decay_start": scheduler.last_epoch,
            "decay_steps": args.decay_epochs * len(train_loader),
            "end_epoch": from_epoch + args.decay_epochs,
        }
    elif args.resume:
        last = run_dir / "last.pt"
        if last.exists():
            state = load_full_state(last)
            history, best, stale = state["history"], state["best"], state["stale"]
            branch = state.get("branch")
        else:
            # Legacy run: only the best weights exist. Resume from them with
            # the LR schedule fast-forwarded; AdamW's moment estimates restart
            # from zero (they re-settle within a few hundred steps).
            history = history_from_log(run_dir / "train.log")
            if not history or not (run_dir / "model.pt").exists():
                raise FileNotFoundError(f"nothing to resume in {run_dir}")
            model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
            best_row = max(history, key=lambda r: r["val_exact_match"])
            best, stale = best_row["val_exact_match"], history[-1]["epoch"] - best_row["epoch"]
            if stale:
                logger.warning(
                    "model.pt is from epoch %d, not the last logged epoch %d", best_row["epoch"], history[-1]["epoch"]
                )
            scheduler.last_epoch = history[-1]["epoch"] * len(train_loader)
    if branch:
        decay["start"], decay["steps"] = branch["decay_start"], branch["decay_steps"]
        end_epoch = branch["end_epoch"]
    if args.resume or branch:
        # Re-derive the LR from the (possibly new) schedule at the restored step.
        for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
            group["lr"] = base_lr * lr_lambda(scheduler.last_epoch)
        start_epoch = history[-1]["epoch"] + 1
        train_loader.batch_sampler.epoch = start_epoch - 1  # keep the per-epoch shuffle sequence
        logger.info(
            "%s at epoch %d (best val_exact=%.4f, stale=%d, lr=%.2e)%s",
            "resuming" if args.resume else "branching",
            start_epoch,
            best,
            stale,
            optimizer.param_groups[1]["lr"],
            f"  decay to 0 by epoch {end_epoch}" if branch else "",
        )

    checkpoint_every = tcfg.get("checkpoint_every")
    patience = tcfg.get("early_stopping_patience")
    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        start, running, steps = time.time(), 0.0, 0
        for images, mask, tgt_in, tgt_out in train_loader:
            nb = device.type == "cuda"
            images, mask = images.to(device, non_blocking=nb), mask.to(device, non_blocking=nb)
            tgt_in, tgt_out = tgt_in.to(device, non_blocking=nb), tgt_out.to(device, non_blocking=nb)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(images, mask, tgt_in)
                loss = criterion(logits.reshape(-1, logits.shape[-1]).float(), tgt_out.reshape(-1))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # clip the true gradients, not the scaled ones
            nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # An fp16 overflow makes the scaler skip optimizer.step() and lower
            # its scale; skip the LR step too so the schedule stays aligned.
            if not amp or scaler.get_scale() >= scale_before:
                scheduler.step()
            running += loss.item()
            steps += 1
            if device.type == "mps" and steps % 25 == 0:
                torch.mps.empty_cache()  # see H_BUCKET note in expression_dataset.py
            if steps % 200 == 0:
                mem = ""
                if device.type == "mps":
                    mem = f"  mps={torch.mps.driver_allocated_memory() / 1e9:.1f}GB"
                elif device.type == "cuda":
                    mem = f"  cuda_peak={torch.cuda.max_memory_allocated() / 1e9:.1f}GB"
                logger.info(
                    "  step %d/%d  loss=%.4f  (%.0fs)%s",
                    steps,
                    len(train_loader),
                    running / steps,
                    time.time() - start,
                    mem,
                )
        metrics = evaluate(model, val_loader, device, eval_criterion, vocab)
        if device.type == "mps":
            torch.mps.empty_cache()
        row = {
            "epoch": epoch,
            "train_loss": running / max(steps, 1),
            **metrics,
            "epoch_seconds": time.time() - start,
            "lr": optimizer.param_groups[1]["lr"],
        }
        if branch:
            row["phase"] = "decay"
        history.append(row)
        logger.info(
            "epoch %d  train_loss=%.4f  val_loss=%.4f  val_exact=%.4f  (%.0fs)",
            epoch,
            row["train_loss"],
            row["val_loss"],
            row["val_exact_match"],
            row["epoch_seconds"],
        )
        if branch:
            # A branch's model is its end-of-decay weights (the model for its epoch budget), not the best epoch.
            best = metrics["val_exact_match"]
            torch.save(model.state_dict(), run_dir / "model.pt")
        elif metrics["val_exact_match"] > best:
            best, stale = metrics["val_exact_match"], 0
            torch.save(model.state_dict(), run_dir / "model.pt")
            logger.info("  new best val_exact=%.4f -> saved", best)
        else:
            stale += 1
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "best": best,
                "stale": stale,
                "branch": branch,
            },
            run_dir / "last.pt",
        )
        if checkpoint_every and not branch and epoch % checkpoint_every == 0:
            shutil.copyfile(run_dir / "last.pt", run_dir / f"ckpt_epoch{epoch:03d}.pt")
            logger.info("  checkpoint ckpt_epoch%03d.pt (lr=%.2e)", epoch, row["lr"])
        if patience and not branch and stale >= patience:
            logger.info("early stopping")
            break

    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "best_val_exact_match": best,
                "epochs_run": len(history),
                "train_size": len(train_records),
                "val_size": len(val_records),
                "param_count": sum(p.numel() for p in model.parameters()),
                "total_training_seconds": sum(r["epoch_seconds"] for r in history),
                "device": str(device),
                "schedule": schedule,
                "branch": branch,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
