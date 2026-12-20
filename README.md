# LaTeXVision

Handwritten math to LaTeX. You write an expression on a browser canvas, and
an image-to-LaTeX transformer reads it straight from the pixels. It handles
superscripts, subscripts, nested scripts and fractions.

On 8,614 held-out expressions written by real people, **64% come back as
exactly the right LaTeX**. On the standard **CROHME 2014** benchmark the
figure is **74.5%** with v4 (13.0M parameters). The smaller v3 (7.6M
parameters) scores 69.7%. Both are above published models of similar size,
but **we train on about 75× more data than those models do**, so this is
not a like-for-like comparison of methods; see
[Compared with published models](#compared-with-published-models). How each
version was improved, and why, is in
[`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md).

<p align="center">
  <img src="docs/images/app-screenshot.webp" width="720"
       alt="LaTeXVision recognizing a handwritten fraction, 4x squared over 5, shown as a rendered equation on a glass result card with its decoded LaTeX tokens" />
</p>

## How it works

```mermaid
flowchart LR
    A[Browser canvas] -->|PNG| B[FastAPI]
    B --> C[Normalize<br/>median glyph → 23 px]
    C --> D[DenseNet-B encoder<br/>stride 8, 912 channels]
    D --> E[2D sinusoidal<br/>positional encoding]
    E --> F[Transformer<br/>context encoder<br/>4 layers]
    F --> G[Transformer decoder<br/>4 layers, beam 5]
    G -->|LaTeX string| A
```

1. **Normalize.** The canvas image is cropped to its ink and rescaled so the
   median glyph is 23 px tall, whatever size the user wrote at. Training,
   evaluation and serving all share this one code path
   (`src/data/expression_images.py`).
2. **Encode.** A DenseNet-B, the encoder used by published handwritten-math
   models, turns the image into a grid of 912-channel features at 1/8
   resolution. A 1×1 conv projects them to 256 dimensions, and a 2D
   sinusoidal positional encoding marks where each cell sits: row and column
   are encoded separately, so "above" and "to the right of" are
   distinguishable.
3. **Add context.** A 4-layer transformer encoder lets every cell attend to
   the whole expression, so a symbol can be read in light of its
   neighbours. To keep it cheap it runs on a 2× pooled grid, and its output
   is added back to the full-resolution features.
4. **Decode.** A 4-layer transformer decoder attends over the grid and emits
   LaTeX one token at a time from a 221-token vocabulary, with beam search
   (width 5).

The current model is **v4**: 13.0M parameters, trained for 100 epochs on a
warmup–stable–decay schedule
([`configs/wsd/dn32_s8.yaml`](configs/wsd/dn32_s8.yaml)). A capacity check
picked the encoder and an epoch study picked the training length; both are
documented in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md). v3 (7.6M
parameters) is the same pipeline with a much smaller CNN encoder, trained for
30 epochs.

## Results

These are scores on the test split, which was used only for this
evaluation. Exact match means the whole canonical token sequence is correct.
Structure match checks only the layout, with every symbol replaced by a
placeholder, so the gap between the two is expressions where the layout was
right but a symbol was misread. Brackets give 95% bootstrap confidence
intervals.

### v4 (current)

The full report is in
[`experiments/expression_benchmark/im2latex_v4/report.md`](experiments/expression_benchmark/im2latex_v4/report.md).

| Test set | n | v4 exact match | Structure match | Token edit rate | v3 exact match |
|---|---:|---:|---:|---:|---:|
| **Human handwriting** (MathWriting + CROHME) | 8614 | **64.1%** [63–65] | 86.0% | 0.059 | 57.8% |
| MathWriting (human) | 7633 | 62.7% [62–64] | 85.7% | 0.058 | 56.3% |
| **CROHME 2014 test set** | 981 | **74.5%** [72–77] | 88.8% | 0.068 | 69.7% |
| Synthetic (HASYv2 glyphs)¹ | 1500 | 84.9% [83–87] | 97.0% | 0.015 | 82.0% |

¹ Scored from the pre-normalized test images, as for v3 (see below).

| By structure (human only) | n | v4 exact | v3 exact |
|---|---:|---:|---:|
| Flat | 1635 | 72.7% | 67.2% |
| Single-level scripts | 4207 | 62.1% | 56.1% |
| Nested scripts | 341 | 46.3% | 39.6% |
| Fractions | 2236 | 65.0% | 58.1% |
| Matrices | 195 | 54.4% | 46.2% |

- **Training.** A constant-learning-rate trunk ran for 80 epochs. The final
  model branches from it at epoch 80 and decays the learning rate to zero
  over 20 more epochs: 19 h on an RTX 2080 with mixed precision.
- **Why 100 epochs.** An epoch study scored budgets from 10 to 100 epochs on
  the full human validation set (16,335 expressions). 100 was best at
  72.35%, and 80 epochs fell 2.3 standard errors short. Validation loss was
  flat from 80 to 100 epochs, so longer training would add little.
- **Fit.** It scores 88.6% on its MathWriting training data against 72.4%
  on validation. The gap widens after 50 epochs, but validation still rose at
  every budget, so it isn't overfitting yet.
- **Latency.** Median latency is 106 ms per expression with beam search at
  batch size 1 on the GPU, and about 1 s on a desktop CPU, which is how the
  API serves it.

### v3

The full report is in
[`experiments/expression_benchmark/im2latex_v3/report.md`](experiments/expression_benchmark/im2latex_v3/report.md).

| Test set | n | v3 exact match | Structure match | Token edit rate |
|---|---:|---:|---:|---:|
| **Human handwriting** (MathWriting + CROHME) | 8614 | **57.8%** [57–59] | 81.3% | 0.075 |
| MathWriting (human) | 7633 | 56.3% [55–57] | 81.0% | 0.073 |
| **CROHME 2014 test set** | 981 | **69.7%** [67–73] | 83.8% | 0.090 |
| Synthetic (HASYv2 glyphs)¹ | 1500 | 82.0% [80–84] | 94.1% | 0.028 |

¹ Scored from the pre-normalized test images, because the raw canvases
weren't on the training PC.

| By structure (human only) | n | Exact |
|---|---:|---:|
| Flat | 1635 | 67.2% |
| Single-level scripts | 4207 | 56.1% |
| Nested scripts | 341 | 39.6% |
| Fractions | 2236 | 58.1% |
| Matrices | 195 | 46.2% |

**Training.** 30 epochs of 80,000 samples each took 4.4 h on an RTX 2080
with mixed precision. The best checkpoint was epoch 29, selected on
human-written validation data only.
- **Fit.** On full human validation (16,335 expressions) v3 scores 64.1%. On
  its own training data it scores 77.6% (MathWriting) and 80.0% (CROHME), so
  it still underfits more than it overfits.
- **Latency.** Median latency is 95 ms per expression with beam search at
  batch size 1 on the GPU.

### Compared with published models

> **Read these numbers with care: we use far more training data.** The
> published models below train only on CROHME's ~8.8k training expressions,
> which is the benchmark's standard protocol. LaTeXVision trains on about
> 665k expressions: CROHME plus MathWriting's human and synthetic ink and
> HASYv2-based synthetic expressions. That extra data, not a better
> architecture, is the main reason our scores are higher. The published
> models add their own architectural ideas (coverage attention, position
> forests, tree-aware modules) to a design like ours, and they would very
> likely beat our architecture if both were trained on CROHME alone. We
> haven't run that CROHME-only experiment, so the table shows what this
> model achieves with extra public data. It is not evidence that our method
> beats theirs.

| Model | Size | Training data | CROHME 2014 exact match |
|---|---|---|---:|
| **LaTeXVision v4** (this repo) | **13.0M params**, DenseNet + transformer | ~665k expressions (CROHME + MathWriting + synthetic) | **74.5%** [72–77] |
| **LaTeXVision v3** (this repo) | **7.6M params** | ~665k expressions (CROHME + MathWriting + synthetic) | **69.7%** [67–73] |
| [PosFormer](https://arxiv.org/abs/2407.07764) (ECCV 2024) | DenseNet + transformer, ~6–10M | CROHME only (~8.8k) | 62.7% |
| [TAMER](https://www.arxiv.org/pdf/2408.08578) (AAAI 2025) | DenseNet + transformer, ~6–10M | CROHME only (~8.8k) | 61.2% |
| [CoMER](https://arxiv.org/pdf/2207.04410) (ECCV 2022) | DenseNet + transformer, ~6–10M | CROHME only (~8.8k) | 59.3% |
| *For scale:* [Uni-MuMER](https://arxiv.org/abs/2505.23566) (NeurIPS 2025) | fine-tuned 3B vision-language model | large multi-source data | 79.7%² |
| *For scale:* Gemini 2.5 Flash, zero-shot | general vision-language model | not disclosed | ≈55%² |

² Averaged over CROHME 2014, 2016 and 2019, as reported in the Uni-MuMER
paper. The Gemini figure is worked out from the margin that paper reports.

v4 is the stronger model, but at 13.0M parameters it is also somewhat
larger than the published small models, so v3 (7.6M) is the size-matched
row. Other differences to keep in mind:
- **Scoring is close but not identical.** Our exact match compares canonical
  token sequences after this repo's LaTeX normalization
  (`src/data/latex_tokenizer.py`). The papers report ExpRate on CROHME's
  official labels. Normalization treats equivalent spellings such as `x^2`
  and `x^{2}` as the same, so it is probably somewhat more forgiving. We
  haven't measured how much.
- **5 test expressions are missing.** The set is 981 of the 986 CROHME 2014
  test expressions. Counting the 5 missing ones as errors gives 69.3% for
  v3 and 74.1% for v4.
- **The test set holds whole equations, not isolated symbols.** The median
  length is 14 LaTeX tokens and the longest is 208, for example
  `\sum^{100}_{k=2}(-1)^{k}\frac{1}{k^{2}}`.

### Compared on MathWriting

[MathWriting](https://arxiv.org/abs/2404.10690) is the largest benchmark for
general handwriting-to-LaTeX. On it the comparison with published models is
fairer than on CROHME, because those models also train on MathWriting's
full human and synthetic data. Published results use character error rate
(CER, lower is better), so we computed ours from the v4 test predictions:

| Model | Size | Input | MathWriting test CER |
|---|---|---|---:|
| CTC Transformer ([MathWriting paper](https://arxiv.org/abs/2404.10690)) | 35M | pen strokes | 5.56% |
| PaLI ([MathWriting paper](https://arxiv.org/abs/2404.10690)) | 700M | image + strokes | 5.95% |
| ICAL (as reported in [GryphOne](https://arxiv.org/abs/2602.03370)) | DenseNet + transformer | image | 6.03% |
| Google Document AI OCR ([MathWriting paper](https://arxiv.org/abs/2404.10690)) | not disclosed | image | 7.17% |
| **LaTeXVision v4** (this repo) | **13.0M** | **image** | **7.28%**³ |
| LaTeXVision v3 (this repo) | 7.6M | image | 9.33%³ |

³ Computed over LaTeX strings joined without spaces. Joining tokens with
spaces lengthens every reference and gives a lower 5.39% for v4 and 6.94%
for v3, so the no-spaces figure is the fairer one. Our normalization differs
from the paper's, and our test set is 7,633 of the official 7,644
expressions, so read this table as a range rather than a ranking. v4's
exact match on this set is 62.7%.

On MathWriting, v4 is roughly level with Google's OCR baseline and behind
the best published models, including the image-based ICAL. It isn't ahead
of the field here. Its CROHME lead comes mostly from training data, as the
previous section explains.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Pretrained weights

The v4 weights haven't been published yet. The only public release,
[v1.0](https://github.com/ryanwhitford/LaTeXVision/releases/tag/v1.0),
holds the original 33-token model and is licensed separately (see
[License notes](#license-notes)). To run v4 now, train it as below.

### Train from scratch

No datasets are committed; see the licenses under [Data](#data). The full
pipeline, from nothing to a served v4 model, is:

```bash
# 1. Symbol classifier on HASYv2. v4 doesn't use it as an encoder, but its
#    train/val/test splits decide which HASYv2 glyphs go into each split of
#    the synthetic expressions, and it powers the single-symbol tester
python -m src.training.train_classifier

# 2. Synthetic HASYv2 expressions
python -m src.data.build_expression_dataset --sources hasy_synth

# 3. The full dataset: vocabulary from the training labels, all of
#    MathWriting and CROHME, plus the synthetic expressions
python -m src.data.build_dataset_v2

# 4. Train v4 on a warmup-stable-decay schedule: a constant-learning-rate
#    trunk for 80 epochs, then a 20-epoch decay branched from its epoch-80
#    checkpoint (about 19 h on an RTX 2080 with mixed precision)
python -m src.training.train_im2latex --config configs/wsd/dn32_s8.yaml --epochs 80
python -m src.training.train_im2latex --config configs/wsd/dn32_s8.yaml \
    --branch-from models/im2latex_wsd/dn32_s8/trunk/ckpt_epoch080.pt \
    --decay-epochs 20 --run-dir models/im2latex_v4

# 5. Evaluate on the test split (beam 5) and render the report
python -m src.evaluation.expression_benchmark --transformer-run models/im2latex_v4 \
    --manifest data/processed/expressions/manifest_v2.jsonl --beam 5 \
    --out experiments/expression_benchmark/im2latex_v4
python -m src.evaluation.benchmark_report \
    --summary experiments/expression_benchmark/im2latex_v4/test_summary.json \
    --out experiments/expression_benchmark/im2latex_v4/report.md

# 6. Serve
uvicorn src.api.main:app --port 8000
```

Add `--resume` to a training command to continue an interrupted run. Then
open `http://127.0.0.1:8000/expression.html`. Open the served URL, not the
HTML file from disk: the page calls the API with relative paths.

To redo the studies that chose the encoder and the epoch count, use
`scripts/wsd_study.py` with the configs in `configs/wsd/`; the protocol is
in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md).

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
[Compared with published models](#compared-with-published-models).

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
  [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md) was made on it, and the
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

## Model

`Im2LatexModel` ([`src/models/im2latex.py`](src/models/im2latex.py)), built
by `build_model` from [`configs/wsd/dn32_s8.yaml`](configs/wsd/dn32_s8.yaml),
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

**Why these choices.** [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md)
records the evidence for each decision:
- **The encoder.** v3's 93k-parameter CNN was the bottleneck: 69% of its
  errors were misread symbols, against 8% wrong structure. A capacity check
  compared the small CNN with four DenseNet-B variants and kept the best.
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

`SymbolClassifier` ([`src/models/classifier.py`](src/models/classifier.py))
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
[`experiments/audit/AUDIT_REPORT.md`](experiments/audit/AUDIT_REPORT.md)).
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

## Project structure

```
latexvision/
├── .github/workflows/      # ci.yml: pytest on push/PR
├── configs/
│   ├── wsd/                # v4 (dn32_s8.yaml) and the capacity-check variants
│   └── ...                 # im2latex_v3.yaml, synthetic_expressions.yaml, classifier.yaml
├── data/                   # raw + processed datasets (gitignored; see Data)
├── docs/                   # OPTIMIZATION.md (how each version was improved),
│                           # TRAINING_ON_PC.md, images/, results/
├── experiments/
│   ├── expression_benchmark/im2latex_v4/   # v4 test report, summary, per-sample predictions
│   ├── expression_benchmark/im2latex_v3/   # v3 test report
│   ├── wsd_epoch_study/dn32_s8/            # epoch study table, summary and curves
│   └── ...                 # stage-1 classifier audit trail
├── models/                 # checkpoints (gitignored): im2latex_v4/, symbol_classifier_v1/
├── scripts/                # wsd_study.py, hp_search.py, bench_gpu.py, train_accuracy.py
├── src/
│   ├── data/               # latex_tokenizer, build_dataset_v2, expression_dataset,
│   │                       # expression_images, inkml, mathwriting, synthetic_expressions, hasy
│   ├── models/             # im2latex.py (DenseNet encoder + transformer), classifier.py
│   ├── training/           # train_im2latex.py, train_classifier.py, evaluate_classifier.py
│   ├── evaluation/         # expression_benchmark.py, benchmark_report.py
│   ├── recognition/        # transformer_engine.py (inference shared by API + benchmark)
│   └── api/                # main.py, inference.py
├── frontend/               # expression.html/js/css (main app), index.html/app.js (symbol tester)
└── tests/
```

## Limitations and next steps

- **The CROHME lead is mostly data.** v4 trains on about 75× more data
  than the published CROHME models. A CROHME-only run would show how the
  architecture itself compares, and re-scoring against CROHME's official
  labels would remove the normalization caveat.
- **On MathWriting, v4 is mid-pack**, roughly level with Google's OCR
  baseline and behind the best published models.
- **Hyperparameters are untuned.** v4 uses v3's settings. The search in
  `scripts/hp_search.py` is designed but hasn't been run.
- **Nested scripts (46%) and matrices (54%)** are the weakest structures.
- **CPU serving is slow** for this model size: about 1 s per expression.
  A GPU, a smaller beam or an exported model would cut that.
- **The v4 weights aren't released yet.**
- **Deployment:** containerize the API.

## License notes

The code is under this repository's [LICENSE](LICENSE) (MIT). The datasets
are not redistributed here, and each keeps its own terms:
- HASYv2 (ODbL 1.0).
- MathWriting (CC BY-NC-SA 4.0, non-commercial).
- CROHME (research use; the organizers ask that it not be redistributed).

Model weights are licensed separately from the code. Any model trained on
MathWriting, v4 included, inherits its non-commercial, share-alike terms.
The weights in the
[v1.0 release](https://github.com/ryanwhitford/LaTeXVision/releases/tag/v1.0)
are under **CC BY-NC-SA 4.0**, for research and educational use; see
`models/MODEL_LICENSE.md` in the archive.
