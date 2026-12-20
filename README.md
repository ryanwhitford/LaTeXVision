# LaTeXVision

Write a math expression by hand in the browser and get the LaTeX back.

<p align="center">
  <img src="docs/images/app-screenshot.webp" width="720"
       alt="LaTeXVision recognizing a handwritten fraction, 4x squared over 5, shown as a rendered equation on a result card with its decoded LaTeX tokens" />
</p>

LaTeXVision is an image-to-LaTeX model trained from scratch in PyTorch, with
a FastAPI backend and a plain JavaScript drawing app. It reads the whole
expression from pixels, including superscripts, subscripts, fractions, roots
and matrices, and it can show which part of your drawing it looked at for
each symbol. The current model (v4) has 13M parameters and was trained on
about 665,000 handwritten and synthetic expressions on a single RTX 2080.

## Results

Scores on held-out test data that was scored once, after the model was
final. Exact match means the predicted LaTeX is entirely correct. Brackets
are 95% confidence intervals.

| Test set | Expressions | v4 exact match | v3 exact match |
|---|---:|---:|---:|
| All human handwriting | 8,614 | **64.1%** [63–65] | 57.8% |
| MathWriting (human) | 7,633 | 62.7% [62–64] | 56.3% |
| CROHME 2014 | 981 | **74.5%** [72–77] | 69.7% |

When v4 is wrong, the layout is usually still right: 86% of predictions have
the correct structure, and most errors are misread symbols. Flat expressions
are easiest (73%) and nested scripts hardest (46%). The full report, with
every prediction, is in
[`experiments/expression_benchmark/im2latex_v4/`](experiments/expression_benchmark/im2latex_v4/report.md).

## How it compares

**MathWriting** is the largest benchmark for general handwriting-to-LaTeX.
The published models below were trained on the same data, so this is the
fairer comparison. Results are character error rate (lower is better):

| Model | Size | MathWriting test CER |
|---|---|---:|
| CTC Transformer, pen-stroke input ([Gervais et al., 2024](https://arxiv.org/abs/2404.10690)) | 35M | 5.56% |
| PaLI, image + strokes ([Gervais et al., 2024](https://arxiv.org/abs/2404.10690)) | 700M | 5.95% |
| ICAL ([as reported by GryphOne](https://arxiv.org/abs/2602.03370)) | DenseNet + transformer | 6.03% |
| Google Document AI OCR ([Gervais et al., 2024](https://arxiv.org/abs/2404.10690)) | not disclosed | 7.17% |
| **LaTeXVision v4** | **13M** | **7.28%** |

v4 is roughly level with Google's OCR baseline and behind the best published
models. The scoring isn't identical: our LaTeX normalization differs from
the paper's, and our test set has 7,633 of the official 7,644 expressions.

**CROHME 2014** is the standard benchmark in research papers. v4 scores
higher than published models of similar size, with an important caveat:

| Model | Size | Training data | CROHME 2014 exact match |
|---|---|---|---:|
| **LaTeXVision v4** | 13M | ~665k expressions | **74.5%** |
| LaTeXVision v3 | 7.6M | ~665k expressions | 69.7% |
| [PosFormer](https://arxiv.org/abs/2407.07764) (ECCV 2024) | ~6–10M | CROHME only, ~8.8k | 62.7% |
| [TAMER](https://arxiv.org/abs/2408.08578) (AAAI 2025) | ~6–10M | CROHME only, ~8.8k | 61.2% |
| [CoMER](https://arxiv.org/abs/2207.04410) (ECCV 2022) | ~6–10M | CROHME only, ~8.8k | 59.3% |

The papers follow the benchmark's convention of training on CROHME alone.
LaTeXVision trains on about 75 times more data, and that is the main reason
for the gap. Their architectures are more specialized than this one and
would likely do better on equal data, which hasn't been tested here. Our
scoring is also slightly more forgiving, because equivalent spellings like
`x^2` and `x^{2}` count as the same answer.

## How it works

```mermaid
flowchart LR
    A[Browser canvas] -->|PNG| B[FastAPI]
    B --> C[Normalize size]
    C --> D[DenseNet encoder]
    D --> E[Transformer<br/>context encoder]
    E --> F[Transformer decoder<br/>beam search]
    F -->|LaTeX| A
```

1. **Normalize.** The drawing is cropped to its ink and rescaled so a
   typical symbol is 23 px tall, whatever size it was written at. Training,
   testing and the live app all use this same function.
2. **Encode.** A DenseNet, the standard encoder in handwritten-math
   research, turns the image into a grid of features at 1/8 resolution. Each
   cell gets a 2D position code so the model can tell "above" from "to the
   right of".
3. **Add context.** Four transformer layers let every part of the image
   attend to the rest of the expression.
4. **Decode.** A transformer decoder writes the LaTeX one token at a time
   from a 221-token vocabulary, using beam search.

The [technical reference](docs/TECHNICAL.md) covers the model, data and
training in full.

## How it was built

Each version came from a measured change. The reasoning and evidence for
every decision are in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md).

- **v4 started from an error analysis.** 69% of v3's mistakes were misread
  symbols and only 8% were wrong structure, which pointed at the image
  encoder: it had 93k parameters, about 1% of the model. Four encoders were
  trained and compared on the same budget, and the best became v4.
- **Training length was chosen from one run instead of nine.** A
  warmup–stable–decay learning-rate schedule lets one long run be branched
  into finished models at 10 to 100 epochs. Comparing all nine cost 161
  epochs of compute instead of 405. Validation accuracy was still rising at
  100 epochs, so that became the training length.
- **The test set stayed untouched.** Every choice was made on a separate
  validation set of 16,335 human-written expressions, and the test set was
  scored only after the model was final.
- **Training and serving share code.** An early version scored 96% in
  testing but about 40% on images prepared the way the API prepares them,
  because training skipped a crop the API applied. Since then one function
  prepares images everywhere, and a test checks that training and the API
  produce identical inputs.
- **Variable-size images are batched efficiently.** Batches are grouped by
  image size and capped by total pixels, which cut wasted padding from 4.2×
  to 1.7×. Mixed precision made training about 2.2× faster on the GPU.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The v4 weights aren't published yet, so the model has to be trained first,
which takes about 19 hours on an RTX 2080. The datasets aren't included; the
[data section](docs/TECHNICAL.md#data) explains where to download each one.

```bash
python -m src.training.train_classifier                      # symbol classifier (needed for synthetic data)
python -m src.data.build_expression_dataset --sources hasy_synth
python -m src.data.build_dataset_v2                          # vocabulary + full dataset

python -m src.training.train_im2latex --config configs/wsd/dn32_s8.yaml --epochs 80
python -m src.training.train_im2latex --config configs/wsd/dn32_s8.yaml \
    --branch-from models/im2latex_wsd/dn32_s8/trunk/ckpt_epoch080.pt \
    --decay-epochs 20 --run-dir models/im2latex_v4
```

Then start the app and open `http://127.0.0.1:8000/expression.html`:

```bash
uvicorn src.api.main:app --port 8000
```

Run the tests with `pytest`. There are 97; the ones that need downloaded
data or a trained model skip themselves.

## Project structure

```
src/
  models/        DenseNet encoder + transformer (im2latex.py), symbol classifier
  data/          tokenizer, dataset building, image normalization, ink rendering
  training/      training loops
  evaluation/    test benchmark and report
  recognition/   inference wrapper shared by the API and the benchmark
  api/           FastAPI server
frontend/        drawing app (HTML, CSS, JavaScript, no build step)
configs/         training configs; v4 is configs/wsd/dn32_s8.yaml
scripts/         epoch study, hyperparameter search, GPU benchmarking
experiments/     test reports and study results (see experiments/README.md)
docs/            OPTIMIZATION.md (how the model was improved), TECHNICAL.md
tests/
```

## Limitations

- On MathWriting, v4 is mid-pack rather than state of the art.
- Its CROHME lead comes mostly from extra training data, and it hasn't been
  compared with other models on equal data.
- The hyperparameters are inherited from v3. A search is set up in
  `scripts/hp_search.py` but hasn't been run.
- Nested scripts (46%) and matrices (54%) are the weakest cases.
- The API runs on CPU, where one prediction takes about a second.
- The trained weights aren't published yet.

## License

The code is MIT-licensed. The datasets keep their own licenses and aren't
redistributed here: MathWriting is CC BY-NC-SA 4.0 (non-commercial), CROHME
is for research use, and HASYv2 is ODbL 1.0. A model trained on MathWriting
falls under its non-commercial terms. The original v1 weights are in the
[v1.0 release](https://github.com/ryanwhitford/LaTeXVision/releases/tag/v1.0)
under CC BY-NC-SA 4.0.
