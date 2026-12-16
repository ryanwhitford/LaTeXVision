# How the model was improved

This is the record of every optimization step from v1 to the current model,
covering what was changed, why, how each choice was tested, and the rule
that made each decision. The README has the headline results. This document
has the reasoning behind them.

| Version | What changed | Human test exact match | CROHME 2014 test |
|---|---|---:|---:|
| v1 | Original: CNN + 4-layer decoder, 33-token vocabulary | 50.9% (n=165)¹ | 49.0% (n=98)¹ |
| v2 | 221-token vocabulary, context encoder, lighter regularization, 9 epochs | 41.6% | 55.1% |
| v3 | v2 trained for 30 epochs | **57.8%** | **69.7%** |
| v4 | DenseNet encoder (growth 32, stride 8), WSD schedule, 100 epochs chosen by the study | **64.1%**² | **74.5%**² |

¹ v1 was only scored on expressions inside its 33-token vocabulary, so its
numbers aren't comparable with later rows. v2's lower human score covers
all 8,614 human test expressions, most of which v1 couldn't represent at all.

² v4 test numbers use the same protocol as v3: all 8,614 human test
expressions, beam search width 5. The 95% confidence intervals are 63–65%
(all) and 72–77% (CROHME 2014). v4 beats v3 on every structure category.
Median latency is 106 ms against v3's 95 ms. Full report:
`experiments/expression_benchmark/im2latex_v4/report.md`. On the validation
set (greedy decoding), v4 scores 72.35% against v3's 64.12% (section 5.3).
v4's hyperparameters are still v3's: the search in section 6 hasn't run.

---

## 1. Evaluation protocol (used for every decision)

Every comparison below uses the same rules, so that decisions can't be tuned
to the test set.

- **The test split is never used for decisions.** It is scored once per
  finished model, for the record.
- **Decisions are made on human-written validation data only.** That is
  MathWriting's validation split (15,671 expressions) plus a held-out CROHME
  set (664), for 16,335 in total.
  - Synthetic data is excluded from validation because the model can learn
    the generator, which makes synthetic scores optimistic.
  - During training, a fixed 2,000-sample subset gives a per-epoch curve.
    Final comparisons use the full 16,335 (`scripts/wsd_study.py eval`).
- **Metric.** Exact match: the whole canonical LaTeX token sequence must be
  correct. Validation decisions use greedy decoding; the test benchmark uses
  beam search (width 5).
- **Noise level.** With 16,335 samples at around 60–66% accuracy, one
  standard error is about **0.37 points**. Differences smaller than that are
  treated as ties.
- **Tie rule: the one-standard-error rule.** When options are within one
  standard error of the best, pick the cheapest one: fewer parameters, fewer
  training hours, fewer epochs. This avoids paying for differences that are
  probably noise.
- **Fit diagnostics.** Each finished model is also scored on 1,000 *training*
  samples per source. The gap between training and validation accuracy shows
  whether the model is underfitting (both low and close together) or
  overfitting (training high and validation falling).
- **What an "epoch" is here.** One epoch is 80,000 samples drawn with
  per-source weights, not a full pass over the 664,800 training expressions.
  That keeps curves comparable across versions. 100 epochs is about 12 full
  passes.

---

## 2. v1 → v2: fix the vocabulary and add capacity

**Diagnosis of v1.** It underfit: only 57–67% exact match on its own
training data. Its 33-token vocabulary also kept just **3%** of MathWriting's
human data, because any expression with a symbol outside the vocabulary had
to be dropped.

**Changes, each justified by that diagnosis:**

| Change | Why |
|---|---|
| Data-derived 221-token vocabulary | Keeps about 100% of MathWriting and CROHME, so far more real handwriting reaches training |
| 4-layer transformer context encoder over the CNN feature grid | v1's decoder read raw local CNN features. Self-attention lets each feature see the whole expression, which matters for layout (fractions, scripts) |
| Dropout 0.2 → 0.1, label smoothing 0.1 → 0.05 | Less regularization, because the model was underfitting rather than overfitting |
| Warm-started CNN trained at 0.5× the main learning rate (was 0.1×) | Lets the pretrained symbol encoder adapt more to whole expressions |
| Checkpoint selection on human-written validation only | Stops synthetic data from steering model selection |

---

## 3. v2 → v3: train longer (9 → 30 epochs)

**Diagnosis of v2.** It was still underfitting when its cosine learning-rate
schedule reached zero:
- validation loss fell every epoch;
- greedy exact match on its own training data (55% human, 58% CROHME) was
  only 3–7 points above unseen data.

A model that has not yet fit its training data needs more training, not
more regularization.

**Change.** The same model, data and peak learning rate, with the cosine
schedule stretched over 30 epochs. Each human example is seen about 6 times
instead of about 2.

**Result.** Human test exact match went from 41.6% to **57.8%**, and CROHME
2014 from 55.1% to **69.7%**.

**Training setup (RTX 2080).** Batch shape and loader workers were picked
with `scripts/bench_gpu.py`:

| Setting | Throughput (expressions/s) | Peak memory |
|---|---:|---:|
| **bs32, 500k px, 4 workers (chosen)** | 111 | 1.46 GB |
| bs64, 1M px, 4 workers | 125 | 2.94 GB |
| 6 or 8 workers | 99–105 | — |

The faster batch-64 setting was rejected for two reasons. It only saved about
12%, and it would halve the steps per epoch, which would confound the
"only the epoch count changed" comparison with v2.

Mixed precision (fp16) was verified to be about 2.2× faster than fp32 on
this card. The full run took 4.4 h.

---

## 4. Architecture size: why the encoder, and why DenseNet growth 32 / stride 8

### 4.1 Where the capacity was missing

Before training anything new, v3 was analyzed to find its bottleneck:

| Evidence | What it shows |
|---|---|
| The CNN encoder was **93k parameters, 1.2%** of the 7.6M total | Almost all capacity sat in the transformers. The part that *sees* the ink was tiny |
| **69%** of test errors were *wrong symbols*, against 8% *wrong structure* | The layout is usually right and the glyphs are misread, which is a visual-recognition failure |
| Training exact match only **77.6%** (MathWriting) and 80.0% (CROHME) | The model can't even fit its training data, so this is underfitting, and more capacity is warranted |

Conclusion: add capacity to the **visual encoder**, not the decoder. The
benchmark also included two decoder-side variants, "deep" (4 residual blocks
added to the CNN, 8.8M) and "wide" (d_model 384, 16.9M). Neither was carried
into training, because the error analysis pointed at the encoder.

### 4.2 Matching the literature standard

The strongest published handwritten-math models all use the same encoder:
DenseWAP, BTTR, CoMER, ICAL, PosFormer and TAMER. It is **DenseNet-B**, and
its dimensions were copied from CoMER's released code:

- **Stem:** 7×7 conv, stride 2, 48 channels, then max-pool.
- **Dense blocks:** 3 blocks of 16 bottleneck layers, with growth rate
  k = 24 and bottleneck width 4k.
- **Transitions:** 1×1 conv halving the channels, then average-pool.
- **Dropout:** 0.2.
- **Output:** 684 channels at 1/16 resolution, projected 1×1 to the
  transformer width (256).

These papers pair it with a 3-layer, 256-wide decoder. Ours keeps 4 layers.

Two variations on the standard were tested:
- **Stride 8 instead of 16.** The second transition's pooling is skipped,
  giving a 2× finer feature grid. Small symbols and sub/superscripts then
  span more grid cells, which targets the wrong-symbol errors directly.
- **Growth rate 32 instead of 24.** A wider encoder, 5.29M instead of 2.98M
  encoder parameters, for more visual capacity.

### 4.3 Speed and memory benchmark

All variants were benchmarked on the RTX 2080 before any training. Speed is
from a warm second pass (150 timed batches, mixed precision):

| Variant | Total params | Expressions/s | Peak memory |
|---|---:|---:|---:|
| base (v3) | 7.6M | 142 | 1.5 GB |
| deep | 8.8M | 120 | 2.0 GB |
| wide | 16.9M | 108 | 2.2 GB |
| dn24_s16 (exact standard) | 10.6M | 102 | 2.0 GB |
| dn24_s8 | 10.6M | 101 | 2.3 GB |
| dn32_s16 | 13.0M | 65 | 2.5 GB |
| dn32_s8 | 13.0M | 58 | 3.0 GB |

Every variant fits comfortably within the 8 GB card.

**A performance bug found and fixed.** The DenseNet first measured at 54
expressions/s, half its real speed.
- **Cause.** Training batches are bucketed by image size, which gives about
  365 distinct batch shapes per epoch. Each shape needs about 300 cuDNN
  execution plans (roughly 100 convolutions, forward and backward). cuDNN's
  default plan cache holds 10,000 plans, so it kept evicting and rebuilding
  them.
- **Fix.** Raising `TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT` to 200,000, set in
  `src/models/im2latex.py`, took the DenseNet from 121 to 361 images/s in an
  isolated test. The cost is about 0.5 GB of RAM.
- **v3 is unaffected.** Its predictions were verified identical before and
  after (300/300 test samples).

### 4.4 Capacity check (the decision)

**Protocol.** Every variant was trained the same way:
- a 15-epoch budget: 12 epochs at a constant learning rate, then a 3-epoch
  decay (the WSD schedule, section 5);
- then scored on the full 16,335-expression human validation set.

The capacity check ran in stages:
1. base (control), dn24_s16 and dn24_s8.
2. The growth-32 encoder, at whichever stride won step 1.

**Decision rule.** The best validation exact match wins. Among variants
within one standard error of it, the cheapest in training hours wins.

| Variant | Val exact match | Val loss | Train exact (MathWriting) | Training hours |
|---|---:|---:|---:|---:|
| base (v3 encoder) | 60.31% | 0.183 | 70.4% | 2.5 |
| dn24_s16 | 59.77% | 0.186 | 69.6% | 2.1 |
| dn24_s8 | 60.57% | 0.182 | 70.2% | 2.3 |
| **dn32_s8** | **61.38%** | **0.178** | **72.6%** | 2.8 |

One standard error is 0.38 points.

**Result: dn32_s8** (13.0M parameters).
- **It wins outright.** It is 0.81 points ahead of the next-best variant and
  1.07 ahead of base, and nothing cheaper is within one standard error.
- **It fits better too.** It has the highest training accuracy *and* the
  lowest validation loss. The extra capacity is being used to fit the data,
  not to memorize it.
- **Stride 8 beats stride 16** (60.57% against 59.77% at growth 24), which
  supports the finer-grid hypothesis for small symbols.

**Known bias, in base's favour.** base starts from a pretrained symbol
encoder, while the DenseNets start from scratch, and 15 epochs favours a
warm start. The DenseNet won anyway, so the decision holds. The real margin
is probably larger at longer budgets.

---

## 5. Epoch count: the WSD study

### 5.1 Why a warmup-stable-decay schedule

With the cosine schedule used up to v3, the learning rate depends on the
total epoch count. Testing 10, 15, 20, ..., 100 epochs would therefore need a
separate full run for each, about 400 epochs of training.

A **warmup-stable-decay (WSD)** schedule avoids that:
- **Warmup:** 2,000 steps, rising to the peak learning rate of 3e-4.
- **Stable phase:** the learning rate holds constant. One "trunk" run trains
  to 80 epochs and saves a checkpoint every 4 epochs.
- **Decay:** for a budget of T epochs, a short branch starts from the
  checkpoint at 0.8·T and lowers the learning rate to zero over the last
  0.2·T epochs, following a 1−√ curve.

This follows Hägele et al. (2024), *Scaling Laws and Compute-Optimal
Training Beyond Fixed Training Durations*. They show WSD matches cosine at
every budget, and that a 20% decay with the 1−√ shape works well.

All 9 budgets cost 80 trunk epochs plus 81 decay epochs, 161 in total,
instead of about 400. The code is
`--branch-from` / `--decay-epochs` in `src/training/train_im2latex.py`, and
the driver is `scripts/wsd_study.py`.

### 5.2 Protocol

- **Budgets:** T = 10, 15, 20, 30, 40, 50, 60, 80, 100 epochs. 100 was the
  agreed ceiling. T = 15 comes from the capacity check, which used the same
  recipe.
- **Scoring:** each branch's final weights are scored on full human
  validation and on 1,000 training samples per source.
- **Decision rule:** choose the **smallest T within one standard error of
  the best validation exact match**. This balances the two failure modes:
  - **Underfitting:** a budget too small is more than one standard error
    below the best, so it is rejected.
  - **Overfitting and waste:** past the peak, validation stops improving or
    falls while training accuracy keeps rising. The rule never picks more
    epochs than the data supports.
- **Overfitting check:** the train−validation gap is tracked at every budget.
  A widening gap *with* flat or falling validation means overfitting. A
  widening gap with rising validation is normal learning.

### 5.3 Results

Full validation set (16,335 human expressions, greedy decoding). The gap is
training minus validation exact match on MathWriting human handwriting.
Source: `experiments/wsd_epoch_study/dn32_s8/` (`study_table.md`,
`study_summary.json`, `study_curves.png`).

| Budget T | Val exact match | Val loss | Train exact (MathWriting) | Train − val gap | Training hours |
|---:|---:|---:|---:|---:|---:|
| 10 | 57.83% | 0.197 | 67.0% | 9.4 pts | 1.9 |
| 15 | 61.38% | 0.178 | 72.6% | 11.4 pts | 2.8 |
| 20 | 63.64% | 0.167 | 75.0% | 11.5 pts | 3.9 |
| 30 | 65.94% | 0.154 | 77.9% | 12.0 pts | 5.8 |
| 40 | 67.74% | 0.146 | 80.0% | 12.3 pts | 7.7 |
| 50 | 69.15% | 0.142 | 81.9% | 12.9 pts | 9.5 |
| 60 | 70.44% | 0.137 | 85.1% | 14.7 pts | 11.4 |
| 80 | 71.56% | 0.131 | 86.9% | 15.4 pts | 15.2 |
| **100** | **72.35%** | **0.130** | 88.6% | 16.2 pts | 19.0 |

Training hours are cumulative for that budget (shared trunk plus its decay
branch). Because the branches share the trunk, the whole study cost about
161 epochs of compute, not the 405 that nine separate runs would have needed.

**Reading:**
- **The new architecture beats v3 at equal training.** At 30 epochs,
  dn32_s8 scores 65.94% against v3's 64.12% on the same validation set, a
  gain of 1.8 points, or about 5 standard errors.
- **Longer training kept paying off, with diminishing returns.** Gains per
  extra 10 epochs: 5.8 points (10→20), 2.3 (20→30), 1.8 (30→40), 1.4
  (40→50), 1.3 (50→60), 0.56 (60→80), 0.40 (80→100).
- **Underfitting is gone by 100 epochs.** Validation loss went from 0.1310
  at 80 epochs to 0.1301 at 100, which is essentially flat. Training past
  100 would buy little.
- **Overfitting is beginning, but it isn't hurting yet.** From 50 epochs on,
  the train−validation gap widens faster (12.9 → 16.2 points), while
  validation accuracy still rises at every budget and validation loss never
  turns upward. That is the edge of the useful range, not past it.
- **The trunk curve agrees.** Over epochs 12–42 at constant learning rate,
  validation loss fell from 0.226 to 0.167. The gain per 10 epochs shrank
  from −0.034 to −0.007, but it never turned upward.

**Chosen epoch count: 100.** The best budget was 100 (72.35%). One standard
error there is 0.35 points, so the rule accepts any budget scoring at least
72.00%. The 80-epoch model (71.56%) falls 0.79 points short, about 2.3
standard errors, so the smallest qualifying budget is 100 itself. The
study's ceiling was 100 epochs, so a longer study could find a slightly
higher optimum. The flat validation loss and the widening gap both say the
remaining gain is small.

---

## 6. Hyperparameter tuning

### 6.1 Current values and where they come from

dn32_s8 uses v2/v3's hyperparameters, plus the DenseNet's literature
defaults:

| Hyperparameter | Value | Justification |
|---|---|---|
| Peak learning rate | 3e-4 | Standard for transformers of this size with AdamW; stable across v1–v3, with no divergence and smooth curves |
| Warmup | 2,000 steps | Avoids early instability from large updates while attention is random |
| Batch size | 32, capped at 500k pixels per batch | Picked for throughput and memory (section 3). Not tuned, see below |
| Decoder dropout | 0.1 | Lowered from v1's 0.2, because the model underfits |
| DenseNet dropout | 0.2 | Literature standard (CoMER and others) |
| Label smoothing | 0.05 | Lowered from 0.1 for the same underfitting reason |
| Weight decay | 0.01 | AdamW default |
| Gradient clipping | 1.0 | Standard guard against occasional large gradients |
| Source weights | MathWriting human 1.0, MathWriting synthetic 0.3, CROHME 2.5, HASY synthetic 1.0 | Real handwriting is about 57% of draws. Synthetic ink is down-weighted because it is cleaner than real writing. CROHME is up-weighted because it is small but closest to its benchmark |
| DenseNet BatchNorm | trainable, encoder at 1.0× learning rate | No pretrained weights to protect, unlike v3's warm-started CNN |

### 6.2 Search design (implemented, not yet run)

A Bayesian search is implemented in `scripts/hp_search.py` and has passed
an end-to-end smoke test. It was deferred to save about 2 days of GPU time.

**Method.** Optuna's **TPE** sampler, a form of Bayesian optimization:
- **Multivariate**, so it models how parameters interact, for example
  learning rate with weight decay.
- **8 random startup trials** before the model takes over.
- **Trial 0 is the current config**, so the search can only match or beat
  the baseline.

**Speed: multi-fidelity with successive halving.** Each trial is a short WSD
run.
- **Checkpoints along the way:** it reports per-epoch validation exact match
  at stable epochs 4, 8 and 12.
- **Pruning:** the pruner stops the bottom half of trials at each checkpoint.
- **Finish:** trials that survive decay over 3 epochs (T = 15), and are then
  scored on full human validation.

Weak trials cost 4 or 8 epochs instead of 15, so 24 trials fit in about 2
days instead of 4.

**Search space:**

| Hyperparameter | Range |
|---|---|
| Peak learning rate | 1e-4 to 1.5e-3, log scale |
| Decoder dropout | 0 to 0.3 |
| DenseNet dropout | 0 to 0.3 |
| Label smoothing | 0 to 0.15 |
| Weight decay | 1e-3 to 0.1, log scale |
| MathWriting synthetic weight | 0.1 to 1.0 |
| CROHME weight | 1 to 5 |

**What is deliberately not searched:**
- **Batch size.** Its effect is mostly coupled to learning rate (larger
  batches want proportionally larger learning rates), so tuning the learning
  rate covers most of it. Batches here are also capped by pixels rather than
  fixed, and their size was picked for throughput (section 3).
- **Epoch count.** It is settled separately by the WSD study, because
  optimizing epochs inside the search would make every trial as long as the
  longest budget.
- **Architecture.** It was settled by the capacity check. Searching it
  jointly would multiply the cost.

**After the search:** the best hyperparameters are retrained at the chosen
epoch count and compared on validation against the study's
default-hyperparameter model. The better one becomes the final model, and
only that one is scored on the test set.

---

## 7. Reproducing

```bash
# Benchmark variants (speed / memory)
python scripts/bench_gpu.py --config configs/wsd/dn32_s8.yaml --passes 2

# Capacity check arm: 12-epoch trunk, 3-epoch decay branch, full-validation eval
python -m src.training.train_im2latex --config configs/wsd/dn32_s8.yaml --epochs 12
python -m src.training.train_im2latex --config configs/wsd/dn32_s8.yaml \
    --branch-from models/im2latex_wsd/dn32_s8/trunk/ckpt_epoch012.pt \
    --decay-epochs 3 --run-dir models/im2latex_wsd/dn32_s8/T015
python -m scripts.wsd_study eval models/im2latex_wsd/dn32_s8/T015 --device cuda

# Epoch study: extend the trunk, branch each budget T from epoch 0.8*T, then report
python -m src.training.train_im2latex --config configs/wsd/dn32_s8.yaml --epochs 80 --resume
python -m src.training.train_im2latex --config configs/wsd/dn32_s8.yaml \
    --branch-from models/im2latex_wsd/dn32_s8/trunk/ckpt_epoch032.pt \
    --decay-epochs 8 --run-dir models/im2latex_wsd/dn32_s8/T040
python -m scripts.wsd_study eval models/im2latex_wsd/dn32_s8/T040 --device cuda
python -m scripts.wsd_study report models/im2latex_wsd/dn32_s8 --out experiments/wsd_epoch_study/dn32_s8

# Hyperparameter search (24 trials, about 2 days on an RTX 2080)
python -m scripts.hp_search --base-config configs/wsd/dn32_s8.yaml \
    --study-dir models/hpsearch/dn32_s8 --trials 24
```

## References

- Hägele et al., 2024. *Scaling Laws and Compute-Optimal Training Beyond
  Fixed Training Durations* (WSD schedule, 1−√ decay).
- Zhao et al., 2022. *CoMER: Modeling Coverage for Transformer-based
  Handwritten Mathematical Expression Recognition*, ECCV
  ([paper](https://arxiv.org/pdf/2207.04410)) (DenseNet-B encoder
  dimensions).
- Zhao et al., 2021. *BTTR: Handwritten Mathematical Expression Recognition
  with Bidirectionally Trained Transformer*
  ([paper](https://arxiv.org/pdf/2105.02412)).
- Zhang et al., 2018. *DenseWAP: Multi-Scale Attention with Dense Encoder*
  ([paper](https://arxiv.org/pdf/1801.03530)).
- Guan et al., 2024. *PosFormer*, ECCV; Zhu et al., 2025. *TAMER*, AAAI
  ([paper](https://ojs.aaai.org/index.php/AAAI/article/view/33190/35345)).
- Akiba et al., 2019. *Optuna* (TPE sampler, successive-halving pruner).
