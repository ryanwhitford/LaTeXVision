"""Measure training memory and speed for an im2latex config on this machine,
before committing to a long run.

It builds the exact batches the training sampler would produce, runs the
heaviest ones first (largest padded image, most attention work, longest
labels) to find peak GPU memory, then times a stretch of ordinary batches to
estimate throughput and how long the configured run will take.

    python -m scripts.bench_gpu --config configs/im2latex_v3.yaml
    python -m scripts.bench_gpu --config configs/im2latex_v3.yaml --amp 0 --batch-size 24 --max-pixels 400000

Command-line flags override the config so settings can be compared without
editing it. Uses real data and augmentation; trains a throwaway copy of the
model (nothing is saved).
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch
import yaml
from torch import nn

from src.data.expression_dataset import BucketBatchSampler, ExpressionDataset, collate, load_manifest
from src.data.latex_tokenizer import PAD, TOKEN_TO_ID, Vocab
from src.models.im2latex import build_model
from src.training.train_classifier import resolve_device


def peak_gb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return 0.0


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/im2latex_v3.yaml")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--max-pixels", type=int)
    p.add_argument("--amp", type=int, choices=[0, 1], help="override training.amp")
    p.add_argument("--workers", type=int, help="override data.num_workers (throughput phase only)")
    p.add_argument("--worst", type=int, default=3, help="heaviest batches per criterion")
    p.add_argument("--timed", type=int, default=60, help="ordinary batches to time")
    p.add_argument("--passes", type=int, default=2, help="timed passes over those batches (last one is reported)")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dcfg, tcfg, mcfg = cfg["data"], cfg["training"], cfg["model"]
    bs = args.batch_size or dcfg["batch_size"]
    max_px = args.max_pixels or dcfg["max_pixels_per_batch"]
    workers = dcfg.get("num_workers", 0) if args.workers is None else args.workers
    device = resolve_device(args.device or tcfg["device"])
    amp = bool(tcfg.get("amp", False) if args.amp is None else args.amp) and device.type == "cuda"

    vocab = Vocab.load(dcfg["vocab"])
    records = load_manifest(Path(dcfg["manifest"]), ["train"], dcfg["train_sources"])
    records = [r for r in records if len(r["tokens"]) <= dcfg.get("max_train_tokens", mcfg["max_len"] - 2)]
    ds = ExpressionDataset(records, Path(dcfg["root"]), augment=dcfg["augment"], cache=False, vocab=vocab)
    sizes = ds.sizes()
    sw = dcfg.get("source_weights")
    key = lambda r: r["source"] + (f"_{r['subsource']}" if r.get("subsource") else "")
    weights = [float(sw.get(key(r), 1.0)) for r in records] if sw else None
    sampler = BucketBatchSampler(
        sizes,
        bs,
        max_pixels=max_px,
        seed=tcfg["seed"],
        weights=weights,
        samples_per_epoch=dcfg.get("samples_per_epoch"),
        max_attention=dcfg.get("max_attention_per_batch"),
    )

    # Every batch of two epochs, scored three ways; the heaviest of each run first.
    batches = [b for _ in range(2) for b in sampler]

    def dims(b):
        h = max(sizes[i][0] for i in b)
        w = max(sizes[i][1] for i in b)
        t = max(len(records[i]["tokens"]) for i in b) + 2
        return len(b), h, w, t

    scored = [(b, *dims(b)) for b in batches]
    pixels = lambda s: s[1] * s[2] * s[3]
    attention = lambda s: s[1] * ((s[2] // 8) * (s[3] // 8)) ** 2  # encoder self-attention on the stride-8 grid
    tokens = lambda s: s[1] * s[4] * ((s[2] // 4) * (s[3] // 4) + s[4])  # decoder cross + self attention
    worst, seen = [], set()
    for crit in (pixels, attention, tokens):
        for s in sorted(scored, key=crit, reverse=True)[: args.worst]:
            if id(s[0]) not in seen:
                seen.add(id(s[0]))
                worst.append(s)
    timed = random.Random(0).sample(batches, min(args.timed, len(batches)))

    model = (
        build_model(
            {**mcfg, "vocab_size": len(vocab), "freeze_trunk_batchnorm": cfg["encoder"]["freeze_batchnorm"]},
            Path(cfg["encoder"]["classifier_run"]),
        )
        .to(device)
        .train()
    )
    trunk_params = sum(p.numel() for p in model.trunk.parameters())
    print(
        f"encoder={mcfg.get('encoder_type', 'classifier')} trunk_params={trunk_params:,} "
        f"trunk_channels={model.trunk_channels} trunk_stride={model.trunk_stride}"
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss(ignore_index=TOKEN_TO_ID[PAD], label_smoothing=tcfg["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def step(batch):
        images, mask, tgt_in, tgt_out = (t.to(device) for t in batch)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(images, mask, tgt_in)
            loss = crit(logits.reshape(-1, logits.shape[-1]).float(), tgt_out.reshape(-1))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    print(
        f"device={device} amp={amp} batch_size={bs} max_pixels={max_px} workers={workers} "
        f"params={sum(p.numel() for p in model.parameters()):,}"
    )
    if device.type == "cuda":
        print(
            f"gpu={torch.cuda.get_device_name()}  total={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB"
        )

    print("\nheaviest batches (batch, height, width, tokens):")
    for s in worst:
        t0 = time.time()
        try:
            step(collate([ds[i] for i in s[0]]))
            sync(device)
            print(f"  {s[1:]}  ok  {time.time() - t0:.2f}s  peak={peak_gb(device):.2f}GB")
        except torch.OutOfMemoryError:
            print(f"  {s[1:]}  OUT OF MEMORY  -> lower --max-pixels or --batch-size")
            return
        if device.type == "mps":
            torch.mps.empty_cache()

    loader = torch.utils.data.DataLoader(
        ds, batch_sampler=timed, collate_fn=collate, num_workers=workers, pin_memory=device.type == "cuda"
    )
    # Pass 1 meets most batch shapes for the first time (cuDNN builds a plan
    # per conv per shape, costly for many-layer encoders); later passes show
    # the warm-cache speed a long run settles at. The estimate uses the last pass.
    for p in range(args.passes):
        n_expr, t0 = 0, None
        for k, batch in enumerate(loader):
            if k == 5:  # skip warm-up batches (worker start)
                sync(device)
                t0, n_expr = time.time(), 0
            step(batch)
            n_expr += batch[0].shape[0]
        sync(device)
        rate = n_expr / (time.time() - t0)
        print(f"  pass {p + 1}: {rate:.1f} expressions/s")
    per_epoch = dcfg.get("samples_per_epoch") or len(records)
    hours = tcfg["epochs"] * per_epoch / rate / 3600
    print(f"\nthroughput: {rate:.1f} expressions/s (data loading included)  peak={peak_gb(device):.2f}GB")
    print(
        f"estimate: {per_epoch / rate / 60:.0f} min/epoch training, ~{hours:.1f} h for {tcfg['epochs']} epochs "
        f"(plus ~2-5 min validation per epoch)"
    )


if __name__ == "__main__":
    main()
