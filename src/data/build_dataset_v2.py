"""Build the v2 expression dataset: a data-derived vocabulary and every
MathWriting / CROHME expression it covers.

    python -m src.data.build_dataset_v2

v1 kept only expressions that fit a fixed 33-token vocabulary -- 3% of
MathWriting's human-written training data. v2 builds the vocabulary from the
training labels themselves (every canonical token in >= --min-df training
expressions) and keeps ~100% of MathWriting and CROHME.

Splits:
- train: MathWriting train (human) + synthetic, CROHME Train_2014 + the
  2012 test set, and v1's synthetic HASYv2 expressions
- val:   human-written only -- MathWriting valid + the CROHME 2013 test set
         (model selection; the HASYv2 synthetic val set is not used)
- test:  MathWriting test, the CROHME 2014 test set, HASYv2 synthetic test

Every image is stored pre-normalized (`norm_image`, via the same
normalize_expression_image the API calls) so training streams small files
instead of caching ~640k images in RAM. Validation and test images are also
stored at canvas scale (`image`) so evaluation runs the full serving path.

Writes manifest_v2.jsonl, vocab_v2.json and summary_v2.json into --out
(the same root as v1, whose manifest and images are left untouched).
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import multiprocessing as mp
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.expression_images import normalize_expression_image
from src.data.inkml import crohme_truth_to_latex, parse_inkml, render_traces
from src.data.latex_tokenizer import SPECIAL_TOKENS, Vocab, canonical_tokens, structure_type, to_latex

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MW_ARCHIVE = REPO_ROOT / "data/raw/mathwriting/mathwriting-2024.tgz"
CROHME_DIR = REPO_ROOT / "data/raw/crohme2019/Task1_and_Task2/Task1_and_Task2/Task1_onlineRec/MainTask_formula"
# MathWriting folder -> (our split, subsource)
MW_SPLITS = {
    "train": ("train", "human"),
    "synthetic": ("train", "synthetic"),
    "valid": ("val", "human"),
    "test": ("test", "human"),
}
# CROHME folder -> our split. 2013's test set is the conventional CROHME
# validation set; 2014's is the benchmark test set.
CROHME_SPLITS = {"Train_2014": "train", "TestINKMLGT_2012": "train", "TestINKMLGT_2013": "val"}


def build_vocab(label_token_lists, min_df: int) -> Vocab:
    """Every canonical token that appears in >= min_df training expressions,
    most frequent first, after the special tokens."""
    df = collections.Counter()
    for tokens in label_token_lists:
        df.update(set(tokens))
    kept = sorted((t for t, c in df.items() if c >= min_df), key=lambda t: (-df[t], t))
    return Vocab(SPECIAL_TOKENS + kept)


def _crohme_files() -> list[tuple[Path, str]]:
    files = []
    for folder, split in CROHME_SPLITS.items():
        files += [(p, split) for p in sorted((CROHME_DIR / "train_extracted/Train/INKMLs" / folder).rglob("*.inkml"))]
    files += [(p, "test") for p in sorted((CROHME_DIR / "valid_extracted").rglob("*.inkml"))]
    return files


def _mw_labels():
    """(split_folder, file_name, canonical_tokens) for every MathWriting expression."""
    with tarfile.open(MW_ARCHIVE, "r|gz") as tar:
        for m in tar:
            parts = m.name.split("/")
            if m.isfile() and m.name.endswith(".inkml") and len(parts) >= 2 and parts[-2] in MW_SPLITS:
                _, ann = parse_inkml(tar.extractfile(m).read())
                yield parts[-2], parts[-1], canonical_tokens(ann.get("normalizedLabel", ""))


def _save(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, compress_level=1)


def _render(job: dict) -> dict | None:
    """Worker: ink (or an existing image) -> normalized PNG (+ canvas PNG
    for evaluation splits) -> manifest record. Module-level so a spawn-based
    process pool can import it."""
    out_root = Path(job["out_root"])
    if "ink" in job:
        traces, _ = parse_inkml(job["ink"])
        canvas = render_traces(traces)
    else:
        canvas = Image.open(out_root / job["image"]).convert("L")
    if canvas is None:
        return None
    norm = normalize_expression_image(canvas)
    if norm is None:
        return None
    rel = f"{job['source']}/{job['split']}/{job['sample_id']}.png"
    norm_rel = f"images_norm/{rel}"
    _save(norm, out_root / norm_rel)
    record = {
        "id": f"{job['source']}/{job['sample_id']}",
        "source": job["source"],
        "split": job["split"],
        "norm_image": norm_rel,
        "norm_h": norm.height,
        "norm_w": norm.width,
        "latex": to_latex(job["tokens"]),
        "tokens": job["tokens"],
        "structure": structure_type(job["tokens"]),
    }
    if job.get("subsource"):
        record["subsource"] = job["subsource"]
    if "image" in job:
        record["image"] = job["image"]
    elif job["split"] != "train":
        record["image"] = f"images_v2/{rel}"
        _save(canvas, out_root / record["image"])
    return record


def _mw_jobs(vocab: Vocab, out_root: Path, skipped: collections.Counter):
    with tarfile.open(MW_ARCHIVE, "r|gz") as tar:
        for m in tar:
            parts = m.name.split("/")
            if not (m.isfile() and m.name.endswith(".inkml") and len(parts) >= 2 and parts[-2] in MW_SPLITS):
                continue
            content = tar.extractfile(m).read()
            _, ann = parse_inkml(content)
            tokens = canonical_tokens(ann.get("normalizedLabel", ""))
            if not tokens or not vocab.covers(tokens):
                skipped["mathwriting_out_of_vocab"] += 1
                continue
            split, subsource = MW_SPLITS[parts[-2]]
            yield {
                "out_root": str(out_root),
                "source": "mathwriting",
                "subsource": subsource,
                "split": split,
                "sample_id": Path(parts[-1]).stem,
                "tokens": tokens,
                "ink": content,
            }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data/processed/expressions")
    parser.add_argument("--min-df", type=int, default=30, help="min training expressions per vocabulary token")
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = parser.parse_args()
    out_root = args.out

    # Pass 1: the vocabulary, from training labels only.
    logger.info("pass 1: reading labels for the vocabulary")
    train_tokens = [toks for folder, _name, toks in _mw_labels() if MW_SPLITS[folder][0] == "train"]
    crohme = [
        (p, split, canonical_tokens(crohme_truth_to_latex(parse_inkml(str(p))[1].get("truth", ""))))
        for p, split in _crohme_files()
    ]
    train_tokens += [toks for _p, split, toks in crohme if split == "train"]
    vocab = build_vocab(train_tokens, args.min_df)
    vocab.save(out_root / "vocab_v2.json")
    logger.info("vocabulary: %d tokens (min_df=%d)", len(vocab), args.min_df)

    # Pass 2: render everything the vocabulary covers.
    skipped = collections.Counter()
    v1 = [json.loads(line) for line in open(out_root / "manifest.jsonl")]
    hasy_jobs = [
        {
            "out_root": str(out_root),
            "source": "hasy_synth",
            "split": r["split"],
            "sample_id": r["id"].split("/", 1)[1],
            "tokens": r["tokens"],
            "image": r["image"],
        }
        for r in v1
        if r["source"] == "hasy_synth" and vocab.covers(r["tokens"])
    ]
    crohme_jobs = []
    for p, split, toks in crohme:
        if toks and vocab.covers(toks):
            crohme_jobs.append(
                {
                    "out_root": str(out_root),
                    "source": "crohme",
                    "split": split,
                    "sample_id": p.stem,
                    "tokens": toks,
                    "ink": p.read_bytes(),
                }
            )
        else:
            skipped["crohme_out_of_vocab"] += 1

    def jobs():
        yield from hasy_jobs
        yield from crohme_jobs
        yield from _mw_jobs(vocab, out_root, skipped)

    records = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(_render, jobs(), chunksize=64), 1):
            if rec is None:
                skipped["unrenderable"] += 1
            else:
                records.append(rec)
            if i % 20000 == 0:
                logger.info("rendered %d", i)

    records.sort(key=lambda r: (r["source"], r["split"], r["id"]))
    with open(out_root / "manifest_v2.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    table = collections.Counter(
        (r["source"] + (f"_{r['subsource']}" if r.get("subsource") else ""), r["split"]) for r in records
    )
    lengths = np.array([len(r["tokens"]) for r in records])
    summary = {
        "vocab_size": len(vocab),
        "min_df": args.min_df,
        "counts": {f"{s}/{sp}": n for (s, sp), n in sorted(table.items())},
        "skipped": dict(skipped),
        "token_length_percentiles": {str(q): int(np.percentile(lengths, q)) for q in (50, 90, 99, 99.9, 100)},
    }
    (out_root / "summary_v2.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
