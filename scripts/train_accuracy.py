"""Exact match on a model's own training data, per source, scored exactly like
validation (greedy decoding, no augmentation, eval mode).

Compare against validation exact match: a small gap with both low means the
model is underfitting (train longer / bigger); training far above validation
means it is memorizing.

    python -m scripts.train_accuracy --run-dir models/im2latex_v3 --device cuda

v2 reference (1,000 samples each): mathwriting_human 55.4%, crohme 58.2%,
mathwriting_synthetic 45.4%, hasy_synth 66.4%; validation 51.6%.
"""

from __future__ import annotations

import argparse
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="models/im2latex_v3")
    p.add_argument("--manifest", default="data/processed/expressions/manifest_v2.jsonl")
    p.add_argument("--root", default="data/processed/expressions")
    p.add_argument("--samples", type=int, default=1000, help="per source")
    p.add_argument("--max-tokens", type=int, default=150, help="same cap as training")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = resolve_device(args.device)
    rec = TransformerRecognizer.load(args.run_dir, device=device)
    model, vocab = rec.model.to(device).eval(), rec.vocab
    crit = torch.nn.CrossEntropyLoss(ignore_index=TOKEN_TO_ID[PAD])
    key = lambda r: r["source"] + (f"_{r['subsource']}" if r.get("subsource") else "")
    groups: dict[str, list[dict]] = {}
    for r in load_manifest(Path(args.manifest), ["train"]):
        if len(r["tokens"]) <= args.max_tokens:
            groups.setdefault(key(r), []).append(r)

    with torch.no_grad():
        for name in ["mathwriting_human", "crohme", "mathwriting_synthetic", "hasy_synth"]:
            if name not in groups:
                continue
            recs = random.Random(1).sample(groups[name], min(args.samples, len(groups[name])))
            ds = ExpressionDataset(recs, Path(args.root), augment=False, cache=False, vocab=vocab)
            dl = DataLoader(
                ds, batch_sampler=BucketBatchSampler(ds.sizes(), 64, max_pixels=500_000, seed=0), collate_fn=collate
            )
            t0 = time.time()
            m = evaluate(model, dl, device, crit, vocab)
            print(
                f"{name:24s} n={len(recs)}  exact={m['val_exact_match']:.1%}  loss={m['val_loss']:.3f}  "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
