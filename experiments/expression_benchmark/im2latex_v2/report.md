## By source

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All test expressions | 10114 | 44.7% [44%–46%] | 70.4% | 0.110 |
| Human handwriting (MathWriting + CROHME) | 8614 | 41.6% [41%–43%] | 69.2% | 0.120 |
| Synthetic (HASYv2 glyphs) | 1500 | 62.1% [60%–64%] | 76.9% | 0.052 |
| MathWriting (human) | 7633 | 39.9% [39%–41%] | 68.8% | 0.120 |
| CROHME 2014 test | 981 | 55.1% [52%–58%] | 72.7% | 0.126 |

## v1-comparable subset (expressions inside v1's 33-token vocabulary)

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All test expressions | 1665 | 63.2% [61%–66%] | 77.4% | 0.056 |
| Human handwriting (MathWriting + CROHME) | 165 | 73.3% [66%–80%] | 81.8% | 0.098 |
| Synthetic (HASYv2 glyphs) | 1500 | 62.1% [60%–64%] | 76.9% | 0.052 |
| MathWriting (human) | 67 | 82.1% [73%–91%] | 85.1% | 0.097 |
| CROHME 2014 test | 98 | 67.3% [58%–77%] | 79.6% | 0.098 |

## By structure (all sources)

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All | 10114 | 44.7% [44%–46%] | 70.4% | 0.110 |
| Flat | 2010 | 59.0% [57%–61%] | 81.2% | 0.129 |
| Scripts (single level) | 4582 | 41.1% [40%–43%] | 68.9% | 0.114 |
| Nested scripts | 716 | 27.9% [25%–31%] | 47.6% | 0.126 |
| Fractions | 2611 | 45.4% [43%–47%] | 72.2% | 0.081 |
| Matrices | 195 | 32.8% [26%–39%] | 51.3% | 0.163 |

## By structure (human handwriting only)

| | n | exact match [95% CI] | structure match | token edit rate |
|---|---:|---:|---:|---:|
| All | 8614 | 41.6% [41%–43%] | 69.2% | 0.120 |
| Flat | 1635 | 52.1% [50%–54%] | 77.6% | 0.150 |
| Scripts (single level) | 4207 | 39.3% [38%–41%] | 68.1% | 0.120 |
| Nested scripts | 341 | 21.1% [17%–26%] | 43.1% | 0.173 |
| Fractions | 2236 | 42.2% [40%–44%] | 70.6% | 0.088 |
| Matrices | 195 | 32.8% [26%–39%] | 51.3% | 0.163 |

## Error buckets (all test expressions)

| missing symbols | extra symbols | wrong symbols | wrong structure |
|---:|---:|---:|---:|
| 1000 | 955 | 3317 | 323 |

Median latency per expression (batch 1, beam search, width 5): 171.2 ms
