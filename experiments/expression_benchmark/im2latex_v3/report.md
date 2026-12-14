> **Note (run on the RTX 2080 PC, 2026-12-13):** this report covers the 8,614 human test expressions only, so "All test expressions" here equals "Human handwriting". The PC bundle didn't include `data/processed/expressions/images/hasy_synth/test` (v1's raw HASYv2 canvases), so the 1,500 synthetic test expressions were scored separately from their pre-normalized `images_norm` copies; see `hasy_from_images_norm/`. On that path v3 = **82.0%** and v2 = 63.0% (v2's official score, on the raw canvases, is 62.1%). For an exact v2-comparable synthetic number, rerun on the Mac, where the raw canvases exist.
## By source

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All test expressions | 8614 | 57.8% [57%–59%] | 81.3% | 0.075 |
| Human handwriting (MathWriting + CROHME) | 8614 | 57.8% [57%–59%] | 81.3% | 0.075 |
| MathWriting (human) | 7633 | 56.3% [55%–57%] | 81.0% | 0.073 |
| CROHME 2014 test | 981 | 69.7% [67%–73%] | 83.8% | 0.090 |

## v1-comparable subset (expressions inside v1's 33-token vocabulary)

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All test expressions | 165 | 80.6% [74%–87%] | 90.9% | 0.061 |
| Human handwriting (MathWriting + CROHME) | 165 | 80.6% [74%–87%] | 90.9% | 0.061 |
| MathWriting (human) | 67 | 83.6% [75%–93%] | 91.0% | 0.054 |
| CROHME 2014 test | 98 | 78.6% [70%–86%] | 90.8% | 0.065 |

## By structure (all sources)

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All | 8614 | 57.8% [57%–59%] | 81.3% | 0.075 |
| Flat | 1635 | 67.2% [65%–69%] | 86.6% | 0.098 |
| Scripts (single level) | 4207 | 56.1% [55%–58%] | 80.9% | 0.074 |
| Nested scripts | 341 | 39.6% [35%–45%] | 63.3% | 0.099 |
| Fractions | 2236 | 58.1% [56%–60%] | 82.5% | 0.054 |
| Matrices | 195 | 46.2% [39%–53%] | 64.1% | 0.093 |

## By structure (human handwriting only)

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All | 8614 | 57.8% [57%–59%] | 81.3% | 0.075 |
| Flat | 1635 | 67.2% [65%–69%] | 86.6% | 0.098 |
| Scripts (single level) | 4207 | 56.1% [55%–58%] | 80.9% | 0.074 |
| Nested scripts | 341 | 39.6% [35%–45%] | 63.3% | 0.099 |
| Fractions | 2236 | 58.1% [56%–60%] | 82.5% | 0.054 |
| Matrices | 195 | 46.2% [39%–53%] | 64.1% | 0.093 |

## Error buckets (all test expressions)

| missing symbols | extra symbols | wrong symbols | wrong structure |
|---:|---:|---:|---:|
| 457 | 372 | 2497 | 306 |

Median latency per expression (batch 1, beam search, width 5): 95.1 ms
