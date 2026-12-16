## By source

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All test expressions | 8614 | 64.1% [63%–65%] | 86.0% | 0.059 |
| Human handwriting (MathWriting + CROHME) | 8614 | 64.1% [63%–65%] | 86.0% | 0.059 |
| MathWriting (human) | 7633 | 62.7% [62%–64%] | 85.7% | 0.058 |
| CROHME 2014 test | 981 | 74.5% [72%–77%] | 88.8% | 0.068 |

## v1-comparable subset (expressions inside v1's 33-token vocabulary)

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All test expressions | 165 | 86.7% [81%–92%] | 94.5% | 0.042 |
| Human handwriting (MathWriting + CROHME) | 165 | 86.7% [81%–92%] | 94.5% | 0.042 |
| MathWriting (human) | 67 | 94.0% [88%–99%] | 98.5% | 0.031 |
| CROHME 2014 test | 98 | 81.6% [74%–89%] | 91.8% | 0.050 |

## By structure (all sources)

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All | 8614 | 64.1% [63%–65%] | 86.0% | 0.059 |
| Flat | 1635 | 72.7% [71%–75%] | 90.9% | 0.073 |
| Scripts (single level) | 4207 | 62.1% [61%–64%] | 85.6% | 0.059 |
| Nested scripts | 341 | 46.3% [41%–52%] | 65.7% | 0.096 |
| Fractions | 2236 | 65.0% [63%–67%] | 87.4% | 0.041 |
| Matrices | 195 | 54.4% [48%–62%] | 74.4% | 0.068 |

## By structure (human handwriting only)

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All | 8614 | 64.1% [63%–65%] | 86.0% | 0.059 |
| Flat | 1635 | 72.7% [71%–75%] | 90.9% | 0.073 |
| Scripts (single level) | 4207 | 62.1% [61%–64%] | 85.6% | 0.059 |
| Nested scripts | 341 | 46.3% [41%–52%] | 65.7% | 0.096 |
| Fractions | 2236 | 65.0% [63%–67%] | 87.4% | 0.041 |
| Matrices | 195 | 54.4% [48%–62%] | 74.4% | 0.068 |

## Error buckets (all test expressions)

| missing symbols | extra symbols | wrong symbols | wrong structure |
|---:|---:|---:|---:|
| 376 | 192 | 2214 | 313 |

Median latency per expression (batch 1, beam search, width 5): 106.3 ms
