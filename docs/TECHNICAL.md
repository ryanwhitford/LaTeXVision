# Technical reference

The details behind the [README](../README.md): the model, the data, how
training works, the API and the tests. How each design choice was made and
tested is in [OPTIMIZATION.md](OPTIMIZATION.md).

- [Model](#model)
- [Data](#data)
- [Vocabulary and tokenizer](#vocabulary-and-tokenizer)
- [Training](#training)
- [Evaluation](#evaluation)
- [API](#api)
- [Frontend](#frontend)
- [Testing](#testing)

## Model

`Im2LatexModel` ([`src/models/im2latex.py`](../src/models/im2latex.py)), built
by `build_model` from [`configs/wsd/dn32_s8.yaml`](../configs/wsd/dn32_s8.yaml),
has **13.0M parameters**:

| Part | Details |
|---|---|
| Encoder | `DenseNetEncoder`, DenseNet-B as in CoMER's released encoder: 7×7 stride-2 conv to 64 channels and a max pool, then 3 dense blocks of 16 bottleneck layers (growth rate 32, dropout 0.2) with 0.5-compression transitions. The second transition skips its pooling, so the output is **912 channels at stride 8** rather than the usual 16: sub/superscripts are only a few pixels of vertical offset. 5.3M parameters, trained from scratch. |
| Projection | 1×1 conv, 912 → 256 |
| Image positional encoding | **2D sinusoidal**: 128 channels encode the row and 128 the column, concatenated to 256 |
| Context encoder | 4 pre-LayerNorm transformer encoder layers (d_model 256, 8 heads, FFN 1024, dropout 0.1) on a 2× average-pooled grid. Their output minus their input is upsampled and added back to the stride-8 features |
| Decoder | Pre-LayerNorm `nn.TransformerDecoder`: d_model 256, **4 layers, 8 heads, FFN 1024, dropout 0.1**, 1D sinusoidal token positions, max length 224 (the longest test expression is 208 tokens) |
| Padding | An image mask, max-pooled down to the feature grid, hides padded regions from attention |
| Decoding | Beam search, width 5, for serving and testing; greedy for validation during training |

## Data

Three sources go into one manifest
(`data/processed/expressions/manifest_v2.jsonl`), built by
`src/data/build_dataset_v2.py`:

| Source | Train | Val | Test | License |
|---|---:|---:|---:|---|
| **[MathWriting](https://arxiv.org/abs/2404.10690)** (Google, 2024), human ink | 229,794 | 15,671 | 7,633 | CC BY-NC-SA 4.0 |
| MathWriting, synthetic ink | 396,014 | — | — | CC BY-NC-SA 4.0 |
| **[CROHME](https://www.cs.rit.edu/~crohme2019/)** 2012–2014, human ink | 9,307 | 664 | 981 | research use only; not redistributable |
| **Synthetic**, real HASYv2 glyphs composed by a grammar | 30,000 | 1,500 | 1,500 | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) (HASYv2) |
| **Total** | **665,115** | **17,835** | **10,114** | |

- **Validation is human-written only** (MathWriting valid plus the CROHME
  2013 test set, 16,335 expressions). Every model choice in
  [`docs/OPTIMIZATION.md`](OPTIMIZATION.md) was made on it, and the
  test split was never used for a decision.
- **Each epoch is 80,000 samples** drawn by source weight (MathWriting
  human 1.0, MathWriting synthetic 0.3, CROHME 2.5, synthetic HASYv2 1.0),
  so CROHME's small set is seen more often and the large synthetic set
  doesn't dominate. 100 epochs is about 12 passes over the training data.
- **Images are stored pre-normalized**, through the same function the API
  calls, so training streams small files instead of holding about 640k
  images in memory. Validation and test images are also kept at canvas
  scale, so evaluation runs the full serving path.

**MathWriting** (`src/data/mathwriting.py`): the 3.1 GB archive holds about
650k small InkML files. The builder streams the `.tgz` directly.
MathWriting's own train, valid and test splits are kept; they separate both
writers and expressions.

```bash
mkdir -p data/raw/mathwriting
curl -L https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz \
  -o data/raw/mathwriting/mathwriting-2024.tgz
```

**CROHME** comes from the CROHME 2019 package (Task 1, online formula
recognition).
- `Train_2014` plus the 2012 test set are used for training.
- The 2013 test set is used for validation.
- The 2014 test set, the standard benchmark split, is used only for
  testing.
- Labels are the InkML `truth` annotations, with the `$…$` wrapper
  stripped.

```bash
mkdir -p data/raw/crohme2019 && cd data/raw/crohme2019
curl -LO https://www.cs.rit.edu/~crohme2019/downloads/Task1_and_Task2.zip
unzip -q Task1_and_Task2.zip "Task1_and_Task2/Task1_and_Task2/Task1_onlineRec/MainTask_formula/*" -x "*__MACOSX*"
cd Task1_and_Task2/Task1_and_Task2/Task1_onlineRec/MainTask_formula
unzip -q Train.zip -d train_extracted && unzip -q valid.zip -d valid_extracted
```

**Synthetic expressions** (`src/data/synthetic_expressions.py`,
`configs/synthetic_expressions.yaml`): a grammar builds expression trees
(rows, glyphs, scripts, fractions and bracketed groups), and a box-layout
renderer places real HASYv2 glyphs to match. Structure types are sampled in
exact equal counts, and layout jitter is deliberately wide so the model has
to learn structure, not fixed offsets. Glyphs for each split come only from
the same split of the symbol classifier's data.

**HASYv2** ([Thoma, 2017](https://doi.org/10.5281/zenodo.259444)):
168,233 handwritten symbols, 32×32, in 369 classes.

```bash
mkdir -p data/raw/hasyv2_download
curl -L "https://zenodo.org/records/259444/files/HASYv2.tar.bz2?download=1" \
  -o data/raw/hasyv2_download/HASYv2.tar.bz2
tar -xjf data/raw/hasyv2_download/HASYv2.tar.bz2 -C data/raw/hasyv2_download/
```

**Rendering.** InkML strokes are parsed by `src/data/inkml.py`, which
handles both the MathWriting and CROHME point formats. They are drawn at
canvas scale (median stroke extent about 100 px, stroke width 10% of that),
matching the app's pen, so every stored image looks like what the browser
actually sends.

## Vocabulary and tokenizer

The tokenizer (`src/data/latex_tokenizer.py`) is LaTeX-aware, not
character-level: `\frac`, `\alpha` and `\begin{matrix}` are single tokens.

The vocabulary is built from the training labels: every canonical token
that appears in at least 30 training expressions is kept. That gives **221
tokens plus 4 special ones** (`<pad> <bos> <eos> <unk>`), and keeps all but
106 of the roughly 660,000 MathWriting and CROHME expressions:

| Group | Examples |
|---|---|
| Digits and letters | `0`–`9`, `a`–`z`, `A`–`Z` |
| Greek | `\alpha \beta \pi \theta \Delta \Omega` … |
| Operators and relations | `+ - = < > \times \cdot \pm \le \ge \ne \approx \equiv \in \subseteq` … |
| Arrows and logic | `\rightarrow \Rightarrow \mapsto \forall \exists \neg \wedge` … |
| Big operators | `\sum \int \prod \oint \iint \bigcup \bigoplus` … |
| Brackets | `( ) [ ] \{ \} \langle \rangle \lfloor \rfloor \lceil \rceil \|` |
| Accents and fonts | `\hat \tilde \vec \dot \overline \underline \mathbb` |
| Structure | `^ _ { } \frac \sqrt \begin{matrix} \end{matrix} & \\` |

**Canonicalization** matters as much as tokenization. The data sources
write the same expression differently, so every label and every model
output goes through `canonicalize` before training or comparison:
- `x^2` and `x^{2}` become the same thing: script and fraction arguments
  are always braced.
- Plain grouping braces are removed.
- `x_{1}^{2}` and `x^{2}_{1}` are ordered the same way, with `^` first.
- Synonyms and cross-source spellings are mapped: `\lt`→`<`, `\leq`→`\le`,
  `\to`→`\rightarrow`, `\dfrac`→`\frac`, and function names such as `\sin`
  are spelled as letters, the way MathWriting writes them.
- Presentation-only commands are dropped: `\left`, `\right`, `\mbox`,
  `\mathrm`, `$` and spacing commands.

That way a match is a match, whichever source's conventions wrote the
label. It also makes our exact match somewhat more forgiving than the
official CROHME metric; see
[How it compares](../README.md#how-it-compares).

## Training

### Image-to-LaTeX transformer (v4)

| Setting | Value |
|---|---|
| Optimizer | AdamW, lr 3e-4, weight decay 0.01, one learning rate for the whole model |
| Schedule | **Warmup–stable–decay**: 2,000 warmup steps, a constant 3e-4 to epoch 80, then decay to zero over the last 20 epochs (1−√ shape). 4,432 steps per epoch |
| Loss | Cross-entropy with label smoothing 0.05, ignoring padding; gradient clipping at 1.0 |
| Augmentation | ±12% scale jitter only. No rotation or shear, because the decoder's job is reading vertical offsets and a sheared superscript can look like a baseline symbol |
| Sequence length | Training samples longer than 150 tokens are dropped |
| Precision | Mixed precision (fp16 autocast with a gradient scaler) on CUDA |
| Model choice | The end-of-decay weights. Training length was chosen beforehand by the epoch study, not by early stopping |

**Why these choices.** [OPTIMIZATION.md](OPTIMIZATION.md) records the
evidence for each decision:
- **The encoder.** v3's 93k-parameter CNN was the bottleneck: 69% of its
  errors were misread symbols, against 8% wrong structure. A capacity check
  compared the small CNN with three DenseNet-B variants and kept the best.
- **The schedule and length.** Warmup–stable–decay lets one constant-rate
  run be branched into any training length. Nine budgets from 10 to 100
  epochs cost about 161 epochs of compute instead of 405.
- **Hyperparameters** are v3's. A search is designed but hasn't been run.

**Batching and memory.** Expression images vary a lot in size:
- **Bucketed batches** (`BucketBatchSampler`). Random batches padded every
  image to the largest one, 4.2× the real pixel count. Sorting within
  shuffled chunks cuts that to 1.7× while keeping batches random across
  epochs.
- **A pixel budget per batch.** Batches hold up to 32 images and at most
  500k padded pixels, so large images get smaller batches. The settings were
  chosen by measuring throughput with `scripts/bench_gpu.py`.
- **Shape buckets.** Heights are padded to multiples of 16, widths to 32
  and sequence lengths to 8, which keeps memory flat. On CUDA, a larger
  cuDNN plan cache (set in `src/models/im2latex.py`) stops the
  ever-changing shapes from evicting compiled kernels.
- **Resumable runs.** A full checkpoint (`last.pt`: model, optimizer,
  scheduler, scaler, history) is saved after every epoch, and the trunk
  keeps one every 4 epochs for branching. `--resume` continues exactly
  where a run stopped.

**Run.** On an RTX 2080, each epoch took about 11.5 minutes and the whole
100 epochs took 19 h. The final model scores **72.4%** exact match on the
full human validation set (v3: 64.1%).

### Symbol classifier

`SymbolClassifier` ([`src/models/classifier.py`](../src/models/classifier.py))
is a 96k-parameter CNN that classifies single handwritten symbols from 25
HASYv2 classes, at 96.4% test accuracy. v4 doesn't use it as an encoder.
Its stratified splits decide which glyphs the synthetic expressions use for
each split, and it serves the single-symbol tester (`POST /recognize`).

```bash
python -m src.training.train_classifier
python -m src.training.evaluate_classifier --run-dir models/symbol_classifier_v1
```

One lesson from it shaped the expression pipeline: **train and serve must
share preprocessing.** Training once skipped a crop the API applied, and
the served model scored about 40% where the test number said 96% (see
[`experiments/audit/AUDIT_REPORT.md`](../experiments/audit/AUDIT_REPORT.md)).
The expression pipeline uses one normalization function everywhere, and a
test enforces it.

## Evaluation

`src/evaluation/expression_benchmark.py` scores a checkpoint on a split with
the same preprocessing and decoding the API uses (both go through
`TransformerRecognizer`). The metrics were fixed before any model was
scored:

- **Exact match:** the canonical token sequences are identical. A 95%
  bootstrap confidence interval is reported for every group.
- **Structure match:** the sequences are identical after every symbol is
  replaced by a placeholder, meaning the layout is right whatever the
  symbol identities.
- **Token edit rate:** token-level Levenshtein distance divided by the
  length of the ground truth.
- **Error bucket**, for wrong outputs:
  - missing symbols: fewer symbols than the ground truth;
  - extra symbols: more symbols than the ground truth;
  - wrong symbols: the same count but different identities;
  - wrong structure: exactly the right symbols in the wrong layout.

Results are grouped by source (plus a pooled "human" group) and by
structure type. The script writes a per-sample JSONL of every prediction and
a summary JSON, which `benchmark_report.py` renders to markdown without
recomputing anything.

## API

```bash
uvicorn src.api.main:app --reload --port 8000
```

The server loads the newest trained model it finds, checking
`models/im2latex_v4`, then v3, v2 and v1. Override this with
`LATEXVISION_TRANSFORMER_DIR`, and the beam width with `LATEXVISION_BEAM`
(default 5). Inference runs on CPU.

- `POST /recognize-expression`: multipart form field `file`, a canvas image
  (RGBA PNGs are flattened onto white). It returns:
  ```json
  {"latex": "\\frac{x^{2}}{3}", "tokens": ["\\frac", "{", "x", "^", "{", "2", "}", "}", "{", "3", "}"]}
  ```
  It returns `400` for a blank canvas and `503` if no checkpoint is loaded.

  With `?explain=true` the response also includes `attention`, showing where
  the decoder looked while emitting each token. It's computed with one extra
  teacher-forced pass that records cross-attention, averaged over heads and
  layers:
  ```json
  "attention": {"grid_h": 24, "grid_w": 47, "box": [212.0, 96.5, 668.2, 329.3], "maps": ["<base64>", "..."]}
  ```
  `maps[t]` is token `t`'s `grid_h × grid_w` map over the encoder's feature
  grid, row-major, as base64 `uint8` scaled to its own peak (255). `box` is
  the region of the *uploaded image* that the grid covers. The server
  inverts the crop-and-rescale normalization
  (`NormalizationGeometry` in `src/data/expression_images.py`), so a client
  can draw the maps directly over its own canvas.
- `GET /health`: `{"status": "ok", "transformer_loaded": bool, "classifier_loaded": bool, "vocab_size": int}`
- `POST /recognize`: single-symbol classification with the stage-1
  classifier (`models/symbol_classifier_v1`, overridable with
  `LATEXVISION_MODEL_DIR`). It returns the top-5 symbols with confidences.

## Frontend

The `frontend/` pages are static and served by the API, with no build step.
Drawing uses Pointer Events, so mouse, trackpad and touch all work.

- **`expression.html`**, the main app, with a liquid-glass theme:
  - **Where the model looked.** Each result shows its decoded tokens as
    glass chips, with structural tokens (`^ _ { } \frac`) in chrome. Hover
    or tap a token to see a heatmap of the decoder's attention for that
    token, drawn over your drawing on both the canvas and the card's
    thumbnail. New results replay the whole sequence once, token by token;
    **Replay** runs it again.
  - **A 3D result deck.** Every recognition becomes a raised glass card that
    tilts toward the cursor. Flip it for the raw LaTeX and a copy button.
    Earlier results stack behind it, and you move through them with swipes,
    the arrow buttons or the ← → keys. The last 12 results, heatmaps
    included, are kept in the browser's `localStorage`.
  - **Undo** removes the last stroke (also Cmd/Ctrl+Z). Strokes are kept
    as point lists and the rest are redrawn exactly as drawn, so the model
    sees the same ink it would have without the mistake.
  - The drawing canvas itself stays plain black on white, exactly what the
    model receives.
  - All motion is switched off when the system is set to reduce motion.
- **`index.html`**: a single-symbol tester for the stage-1 classifier.

The favicon (`favicon.svg`, with PNG fallbacks for older browsers and iOS)
is a liquid-glass Σ. The server sends `Cache-Control: no-cache` for
frontend files, so browsers revalidate them and never keep serving a stale
UI after an update.

## Testing

```bash
pytest
```

There are **97 tests**. Tests that need downloaded data or a trained
checkpoint skip themselves when those are absent, so CI
(`.github/workflows/ci.yml`) runs the rest on a clean checkout.

| File | Tests | Covers |
|---|---:|---|
| `test_latex_tokenizer.py` | 36 | Tokenizing commands versus characters; equivalent LaTeX canonicalizing equal, including cross-source spellings and matrices; vocabulary building by document frequency with fixed special ids; encode/decode round trip; structure classification and skeletons |
| `test_im2latex.py` | 17 | The DenseNet encoder matching the CoMER standard and its grid size; DenseNet models masking padding and reloading from `model_config.json`; the warmup–stable–decay schedule staying flat until a branch decays it to zero; the context encoder keeping the decoder's grid; beam search of width 1 equalling greedy; 2D positional encoding; cross-attention extraction; resume-history recovery; an accuracy floor for the released v1.0 checkpoint |
| `test_expression_data.py` | 14 | The normalization contract; **dataset and serving producing identical tensors**, including for pre-normalized records; weighted epochs that are deterministic and respect source weights; the bucket sampler and its pixel and attention budgets; collate padding to shape buckets; both InkML point formats; the synthetic grammar and its resampling-halo regression |
| `test_api.py`, `test_api_expression.py` | 10 | `/recognize-expression` with a tiny untrained checkpoint (schema, `?explain=true` attention maps, `400` on a blank canvas, `503` without a checkpoint); health; the static frontend and its no-cache header; `/recognize` |
| `test_expression_benchmark.py` | 4 | Edit distance; error-bucket taxonomy; structure versus identity scoring; report rendering |
| `test_classifier.py`, `test_data.py`, `test_evaluate.py`, `test_train_inference_consistency.py` | 16 | The stage-1 classifier: model shapes, HASYv2 loading and stratified splits, evaluation metrics and bootstrap intervals, and train/serve preprocessing parity |
