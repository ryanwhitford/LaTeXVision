# Experiments

Results and write-ups behind the numbers in the main README. Nothing here is
needed to run the project.

## Expression recognition

| Folder | What's in it |
|---|---|
| [`expression_benchmark/im2latex_v4/`](expression_benchmark/im2latex_v4/report.md) | Test report for the current model (v4), with every prediction in `test_per_sample.jsonl` |
| [`expression_benchmark/im2latex_v3/`](expression_benchmark/im2latex_v3/report.md) | The same report for v3 |
| `expression_benchmark/im2latex_v1/`, `im2latex_v2/` | Reports for earlier versions, kept for the record |
| [`wsd_epoch_study/dn32_s8/`](wsd_epoch_study/dn32_s8/study_table.md) | The study that chose v4's training length: accuracy and loss at 10 to 100 epochs, plus curves |

How these experiments were designed and what was decided from them is in
[`docs/OPTIMIZATION.md`](../docs/OPTIMIZATION.md).

## Symbol classifier

These come from the first phase of the project, which trained a
single-symbol classifier on HASYv2. Each folder holds a script and a short
write-up. `results.csv` logs every run with its settings and the decision
taken.

| Folder | Question it answered |
|---|---|
| [`baseline/`](baseline/BASELINE.md) | The reference checkpoint every later change was measured against |
| [`audit/`](audit/AUDIT_REPORT.md) | Does training preprocess images the same way the API does? (It didn't, and fixing it took real-input accuracy from about 40% to 97%) |
| [`dataset_integrity/`](dataset_integrity/INTEGRITY_REPORT.md) | Corrupt files, duplicates, possible leakage and class balance in HASYv2 |
| [`error_analysis/`](error_analysis/ERROR_ANALYSIS.md) | Which symbols get confused with which, and why |
| [`div_bias_investigation/`](div_bias_investigation/FINDINGS.md) | A reported bias toward `÷`, traced to stroke thickness |
| [`browser_handwriting/`](browser_handwriting/RESULTS.md) | Accuracy on symbols drawn live in the browser app |
