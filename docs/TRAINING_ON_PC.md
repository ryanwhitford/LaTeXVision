# Training v3 on the RTX 2080 PC: instructions for Claude

You are Claude Code on Ryan's Windows desktop with an NVIDIA RTX 2080 (8 GB
VRAM). The job is to train **v3** of the LaTeXVision image-to-LaTeX model:
the same model and data as v2, on a **30-epoch** schedule instead of 9. The
goal is to find out whether longer training improves accuracy. Work through the
steps in order and report back to Ryan after each step marked **Report**.

## Why this run exists

v2 trained for 9 epochs on a cosine learning-rate schedule. When the schedule
reached zero, the model was still clearly underfitting:

- Validation loss fell every epoch: 1.464, 0.768, 0.524, 0.376, 0.325, 0.288,
  0.275, 0.262, 0.257.
- Validation exact match (human handwriting, greedy decoding) rose every
  epoch: 4.4, 18.3, 28.7, 36.9, 43.2, 48.2, 48.6, 50.8, 51.6%.
- Exact match on its **own training data** was only 55.4% for MathWriting
  human, 58.2% for CROHME, 45.4% for MathWriting synthetic and 66.4% for
  HASYv2 synthetic. That is 3–7 points above unseen data, so the model isn't
  memorizing: it can't even fit what it trained on.
- Each human example was seen only ~2 times, and about half of the synthetic
  data was never drawn.

v3 keeps the same peak learning rate (3e-4) and stretches the cosine decay
over 30 epochs, which gives about 3.3× as many meaningful updates.

**v2 test results to beat** (`experiments/expression_benchmark/im2latex_v2/report.md`,
beam search width 5):

| Test set | n | v2 exact match |
|---|---:|---:|
| Human handwriting (MathWriting + CROHME) | 8,614 | 41.6% |
| MathWriting (human) | 7,633 | 39.9% |
| CROHME 2014 | 981 | 55.1% |
| Synthetic (HASYv2) | 1,500 | 62.1% |
| v1-comparable human subset | 165 | 73.3% |

## Rules

- **Never change `training.epochs` once the run starts.** The learning-rate
  schedule is computed from it, so changing it mid-run (including between
  resumes) makes the learning rate jump.
- Don't modify or delete anything under `models/im2latex_v2`,
  `models/symbol_classifier_v1`, `data/processed/expressions`, or
  `experiments/expression_benchmark/im2latex_v2`. They are the baseline and the
  data.
- Don't commit, push, or publish anything unless Ryan asks.
- Ask Ryan before changing Windows power, sleep, or system settings.
- If something fails, report the exact error and what you tried; don't paper
  over it.

## 1. Environment

The project folder was copied from Ryan's Mac with git history, uncommitted v2
work, the processed dataset, and the v2 and classifier checkpoints.

1. Run `nvidia-smi`. It should show the RTX 2080 and a working driver.
2. Create a virtual environment with Python 3.11 or 3.12 in the project root:
   `py -3.12 -m venv .venv`, then `.venv\Scripts\activate`.
3. Install a **CUDA** build of PyTorch first. Check pytorch.org's install
   selector for the current command, which looks like
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX`.
   The 2080 is compute capability 7.5 (Turing), so pick a CUDA build that
   still supports sm_75.
4. Then run `pip install -r requirements.txt`. torch is already installed, so it
   won't be replaced.
5. Verify the install, and that the GPU's tensor cores work in fp16:
   ```
   python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(), torch.cuda.get_device_capability()); x=torch.randn(1024,1024,device='cuda',dtype=torch.float16); print((x@x).float().abs().mean().item())"
   ```
6. Run `python -m pytest -q`. Expect 92 tests to pass.
7. Check the data is complete: `data/processed/expressions/manifest_v2.jsonl`,
   `vocab_v2.json`, `images_norm/` (~640k PNGs) and `images_v2/` (val/test)
   exist. `models/symbol_classifier_v1/model.pt` must exist, because the encoder
   warm-starts from it.

**Report:** GPU, driver, torch and CUDA versions, and the test result.

## 2. Check mixed precision (AMP)

`configs/im2latex_v3.yaml` turns on `training.amp: true`, which means fp16
autocast with loss scaling, on CUDA only. It was written and tested on the Mac,
where AMP is disabled, so **its CUDA path has never run**. Check it before
trusting a 30-epoch run to it.

Compare two short runs that differ only in AMP. Use a throwaway run folder;
`models/im2latex_v3` must stay empty until the real run:

```
python -m src.training.train_im2latex --config configs/im2latex_v3.yaml --max-train 20000 --max-val 300 --epochs 2 --run-dir models/_smoke_amp
```

Then run the same command with AMP off: copy the config to a scratch file with
`amp: false`, and use `--run-dir models/_smoke_fp32`.

Both runs should show finite, similar, falling losses. AMP will be a bit noisy,
but there should be no NaN and no loss stuck flat. The step log prints
`cuda_peak=` memory every 200 steps.

If AMP misbehaves (NaN loss, or loss that doesn't fall while fp32 does), set
`amp: false` in the v3 config and continue in fp32. Mention it in your report.

The relevant code is in `src/training/train_im2latex.py`:
- `torch.autocast` covers the forward pass.
- `GradScaler` scales the loss and is unscaled before gradient clipping.
- The scheduler steps only when the scaler didn't skip the optimizer step.
- The scaler state is saved in `last.pt` for exact resume.

Delete the two `models/_smoke_*` folders afterwards.

**Report:** AMP vs fp32 losses and step times, and the decision.

## 3. Tune for the 2080

Use `scripts/bench_gpu.py`. It builds the batches the training sampler would
really produce, runs the heaviest ones first to find peak memory, then times
ordinary batches (including data loading) and estimates hours for the run.
Command-line flags override the config:

```
python -m scripts.bench_gpu --config configs/im2latex_v3.yaml
python -m scripts.bench_gpu --config configs/im2latex_v3.yaml --batch-size 48 --max-pixels 700000
python -m scripts.bench_gpu --config configs/im2latex_v3.yaml --workers 8
```

What to tune:

- **`max_pixels_per_batch`** (v2: 500,000) and **`batch_size`** (v2: 32) set
  how big batches get. MathWriting images are wide, so most batches hit the
  pixel cap before the batch-size cap (v2 averaged ~18 images per batch). Raise
  them only while throughput actually improves.
- **`num_workers`** (v3 default: 4). If the GPU sits idle waiting for images,
  more workers help. Check GPU utilisation in `nvidia-smi` during a bench, and
  try 4, 6 or 8.
- **Memory limit:** the heaviest-batch peak must stay at or below ~6.5 GB on
  the 8 GB card. That leaves headroom for fragmentation and the Windows display.
  An out-of-memory error at hour 10 costs more than a few percent of speed.

Constraints:

- Keep `samples_per_epoch: 80000`, so v3's epochs compare one for one with
  v2's.
- Keep the learning rate (3e-4), warmup (2,000 steps) and everything under
  `model:`. Batch size changes how many steps an epoch takes, but the schedule
  is defined in steps per epoch × epochs, so it adapts on its own.
- Don't push `batch_size` past ~64 without asking. Much larger batches would
  usually want a learning-rate change, which would confound the experiment.

Write the chosen values into `configs/im2latex_v3.yaml`, with a short comment
giving the measured peak memory and throughput.

**Report:** a small table of the settings tried (peak GB, expressions/s), the
choice, and the estimated total hours. For reference, the Mac trained at ~26
expressions/s, which is ~43 min per epoch.

## 4. Launch the 30-epoch run

The trainer logs to the console, so save it with `Tee-Object`. Run it in a
terminal that stays open, not a session that ends with the chat:

```
mkdir models\im2latex_v3
python -m src.training.train_im2latex --config configs/im2latex_v3.yaml 2>&1 | Tee-Object -FilePath models\im2latex_v3\train_console.log -Append
```

- The PC must not sleep during the run. Ask Ryan how he wants that handled:
  Windows power settings, or keeping the session awake.
- **If it stops** (crash, reboot, Ryan needs the GPU), continue exactly where
  it left off. `last.pt` is saved after every epoch:
  ```
  python -m src.training.train_im2latex --config configs/im2latex_v3.yaml --resume 2>&1 | Tee-Object -FilePath models\im2latex_v3\train_console.log -Append
  ```
- Every epoch the run saves `model.pt` if it has the best validation exact match
  so far, and `last.pt` for resuming. It stops early if validation doesn't
  improve for 10 epochs.

## 5. Monitoring: what healthy looks like

Each epoch prints `train_loss`, `val_loss` and `val_exact`.

- **Training loss is higher than validation loss. That's expected.** Training
  runs with dropout, augmentation and label smoothing; validation runs without
  them. Compare each curve's trend, not one against the other.
- **Mid-run, v3 can trail v2 at the same epoch.** Its learning rate stays high
  for longer, which explores more and settles later. Judge v3 by the end of the
  run, and by whether it keeps improving while the learning rate is still
  meaningful.
- **Good signs:** validation loss keeps falling and validation exact match
  keeps rising past v2's final 51.6%.
- **Overfitting:** training loss keeps falling while validation loss rises for
  several epochs. The best checkpoint is still kept, so just report it.
- **Problems to report immediately:** NaN loss, loss climbing sharply, repeated
  out-of-memory errors, or epochs much slower than the benchmark predicted.

## 6. After training

1. **Test benchmark** (beam search width 5, same as v2):
   ```
   python -m src.evaluation.expression_benchmark --transformer-run models/im2latex_v3 --manifest data/processed/expressions/manifest_v2.jsonl --beam 5 --device cuda --out experiments/expression_benchmark/im2latex_v3
   python -m src.evaluation.benchmark_report --summary experiments/expression_benchmark/im2latex_v3/test_summary.json --out experiments/expression_benchmark/im2latex_v3/report.md
   ```
2. **Training-data accuracy**, to compare the train-vs-validation gap against
   v2's (reference numbers are in the script's docstring):
   ```
   python -m scripts.train_accuracy --run-dir models/im2latex_v3 --device cuda
   ```
3. **Report:** a v2 → v3 table for every row in "v2 test results to beat"
   above, plus:
   - the per-epoch validation curve;
   - the best epoch and whether early stopping triggered;
   - total training hours;
   - the training-data accuracies and the gap to validation;
   - a plain verdict on whether longer training helped, by how much, and
     whether the curve suggests more epochs would help further.

## 7. Bringing results back to the Mac

Ryan will copy these back:
- `models/im2latex_v3/`: `model.pt`, `model_config.json`, `vocab.json`,
  `config.yaml`, `history.json`, `summary.json` and `train_console.log`.
  `last.pt` is only needed to continue training.
- `experiments/expression_benchmark/im2latex_v3/`
- any code changes (list the files you changed and why)

On the Mac, the app serves whichever model `src/api/main.py` points to
(currently `im2latex_v2`). Switching the app to v3 is a separate decision for
Ryan.
