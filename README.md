# Reproducing “Decoupled Weight Decay Regularization” (AdamW)

CMP4509 Introduction to Deep Learning, term project.

**Group:** Bahar Coşkun (2200552), Şükrü Berkay Eroğlu (2200354)
**Original paper:** Ilya Loshchilov and Frank Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019 ([OpenReview](https://openreview.net/forum?id=Bkg6RiCqY7)).
**Report:** *Reproducing “Decoupled Weight Decay Regularization”*, CMP4509 term project report (PDF submitted to the course).

## Overview

The paper argues that L2 regularization and weight decay are the same thing for SGD but not for Adam, and proposes AdamW, which applies the weight decay directly to the weights instead of through the gradient. We reproduce this as one chain of three experiments, all in PyTorch with our own optimizer implementation (`MyAdam`), 3 to 5 seeds per configuration, mean ± std, and hyperparameters chosen on validation data only:

1. **Cause (theory, Part 1).** L2 with λ′ = λ/α equals weight decay for SGD (Prop. 1) but not for Adam (Prop. 2), because Adam divides the L2 gradient by √v̂. As a result, Adam + L2 shrinks small-gradient weights much more than large-gradient ones.
2. **Consequence for tuning (Part 2, paper Fig. 2).** Because of this coupling, the best L2 coefficient for Adam moves when the learning rate changes, while the best AdamW weight decay stays fixed.
3. **Consequence for accuracy (Part 3, paper Sec. 4.3–4.4, Fig. 3).** With the weight decay tuned per method, AdamW reaches a lower test error than Adam + L2.

## Headline results

| Experiment | Paper | Ours (mean ± std) |
|---|---|---|
| Part 1: L2 vs weight decay, λ′ = λ/α (Digits, small MLP, 3 seeds) | Equal for SGD, different for Adam | Max parameter gap: SGD (9.6 ± 0.3)×10⁻⁷, Adam 0.309 ± 0.013 |
| Part 2: shift of the best weight decay across lr 1e-4 … 3e-3 (CIFAR-10, 3 seeds) | Adam + L2 shifts, AdamW fixed | Adam + L2 moves 3 grid steps, AdamW 0 steps |
| Part 3: test error at lr = 1e-3 (CIFAR-10, 5 seeds) | AdamW ~15 % relative better | AdamW 9.21 ± 0.27 %, Adam + L2 10.04 ± 0.16 %, Adam 10.88 ± 0.34 %; AdamW better in 5/5 paired seeds (8.3 % relative) |

The smaller gain in Part 3 is expected from the scale-down (1.1M-parameter CNN and 15 epochs instead of a 26 2x96d ResNet and up to 1800 epochs). Every scale-down and deviation is listed in the report.

## Repository structure

```
README.md
01_theory/
  01_theory.ipynb                    # Part 1: theory checks and optimizer validation (CPU)
  results/                           # numbers and figure used in the report
02_lr_wd_heatmap/
  02_lr_wd_heatmap.ipynb             # Part 2: learning rate x weight decay grid (T4 GPU)
  results/
03_generalization/
  03_generalization.ipynb            # Part 3: AdamW vs Adam + L2 generalization (T4 GPU)
  results/
```

Every notebook is committed with the outputs of the run used in the report and runs top to bottom on free Colab or Kaggle. Part 2 and Part 3 use the same data split (seed 12345), model, `MyAdam` optimizer, augmentation and cosine schedule.

## Part 1: theory and optimizer validation

| Claim tested | Notebook | Runtime |
|---|---|---|
| L2 = weight decay for SGD (Prop. 1) but not for Adam (Prop. 2); Adam + L2 shrinks small-gradient weights more | [`01_theory/01_theory.ipynb`](01_theory/01_theory.ipynb) | ~1 min, CPU |

**How to run**

1. Open `01_theory/01_theory.ipynb` in Google Colab (File → Upload notebook, or open it from GitHub).
2. Select a CPU runtime (Runtime → Change runtime type → CPU).
3. Runtime → Run all.

The notebook needs only PyTorch, scikit-learn, NumPy, pandas and Matplotlib, which Colab already has. The Digits dataset ships with scikit-learn, so nothing is downloaded. It prints the library versions it used, runs every check and experiment with seeds 0, 1 and 2, and writes to `results/`:

| File | Content |
|---|---|
| `part1_equivalence.csv` | Experiment 1: SGD and Adam gap for λ′ = λ/α (mean, std, seeds) |
| `part1_l2_sweep.csv` | Experiment 1: Adam + L2 sweep over λ′, per seed, max-abs and relative L2 gaps |
| `part1_l2_sweep_diagnostic.csv` | Experiment 1b: largest parameter movement per run and where the max gap occurs |
| `part1_shrinkage.csv` | Experiment 2: raw final weight ratio per gradient-scale group |
| `part1_shrinkage_normalized.csv` | Experiment 2: normalized ratios |
| `part1_shrinkage_by_seed.csv` | Experiment 2: per-seed raw data |
| `part1_regularization.png` | Report figure (panels A–C) |

Re-running on another PyTorch version can change the smallest gaps in the last digits but no conclusion.

## Part 2: learning rate × weight decay heatmap (paper Fig. 2)

| Claim tested | Notebook | Runtime |
|---|---|---|
| With Adam + L2 the best weight decay shifts with the learning rate; with AdamW it stays fixed | [`02_lr_wd_heatmap/02_lr_wd_heatmap.ipynb`](02_lr_wd_heatmap/02_lr_wd_heatmap.ipynb) | ~72 s per run on a T4 GPU, 120 runs (~2.5 h) |

**How to run**

1. Open `02_lr_wd_heatmap/02_lr_wd_heatmap.ipynb` in Google Colab and select a **T4 GPU** runtime (Runtime → Change runtime type → T4 GPU). On Kaggle: Settings → Accelerator → GPU T4, Internet on.
2. Runtime → Run all, and allow Google Drive access when asked. Results are written to `MyDrive/CMP4509_AdamW/results/`, so if the session disconnects, Run all again continues where it stopped.
3. CIFAR-10 is downloaded by torchvision on the first run.

Setup: a 6-layer CNN (~1.1M parameters) on CIFAR-10 with a fixed 45k/5k train/validation split and the 10k test set; 15 epochs, batch size 128, cosine schedule; seeds 0, 1 and 2. Main grid: learning rate ∈ {1e-4, 3e-4, 1e-3, 3e-3} × 4 weight-decay values per method (96 runs), plus one edge-check column per method (AdamW λ = 3e-3, Adam + L2 λ′ = 3e-2; 24 runs). Hyperparameters are chosen on the **validation** error; the test error is reported only for the selected settings.

**Reusing our results without retraining.** Training cells skip every (method, lr, wd, seed) that is already in the CSVs. Copy `02_lr_wd_heatmap/results/part2_grid_val.csv` and `02_lr_wd_heatmap/results/part2_grid_ext.csv` into `MyDrive/CMP4509_AdamW/results/` (or into `results/` next to the notebook when running outside Colab) and Run all: apart from a 1-epoch speed test, the notebook skips training and only rebuilds the heatmaps and tables.

| File | Content |
|---|---|
| `part2_grid_val.csv` | Main grid, 96 runs: method, lr, wd, seed, train loss, validation error, test error |
| `part2_grid_ext.csv` | Edge-check column, 24 runs, same columns |
| `part2_best_wd_per_lr.csv` | Best weight decay per learning rate (chosen on validation) and its test error |
| `part2_heatmaps.png` | Report figure: validation-error heatmaps for Adam + L2 and AdamW (mean ± std over 3 seeds; red = best cell) |

## Part 3: generalization of AdamW vs Adam + L2 (paper Sec. 4.3–4.4, Fig. 3)

| Claim tested | Notebook | Runtime |
|---|---|---|
| With the weight decay tuned per method at lr = 1e-3, AdamW reaches a lower test error than Adam + L2 (paper: ~15 % relative) | [`03_generalization/03_generalization.ipynb`](03_generalization/03_generalization.ipynb) | ~77 s per run on a T4 GPU, 18 runs (~25 min) |

**How to run**

1. Open `03_generalization/03_generalization.ipynb` in Google Colab and select a **T4 GPU** runtime.
2. Runtime → Run all, and allow Google Drive access when asked. Results are written to `MyDrive/CMP4509_AdamW/results/part3/`. If the session disconnects, Run all again continues where it stopped (finished runs are read from `part3_runs.csv`).
3. CIFAR-10 is downloaded by torchvision on the first run and then copied to `MyDrive/CMP4509_AdamW/data`, so later sessions skip the download.

Setup: lr = 1e-3 for Adam, Adam + L2 and AdamW; weight decay 1e-3 for Adam + L2 (λ′) and AdamW (λ), the values with the lowest **validation** error at lr = 1e-3 in the Part 2 grid; 15 epochs, batch size 128; seeds 0–4 (SGD with momentum, an *untuned* reference: seeds 0–2). Validation error and training loss (on a fixed 5,000-image subset of the training data, without augmentation) are recorded after every epoch. The test error is computed once at the end of each run.

The notebook reports the main claim (paired AdamW vs Adam + L2 test error), the same-training-loss comparison, the effect of L2 on plain Adam, and a mechanism check (median weight ratio against plain Adam by gradient-scale group, the CIFAR-10 version of Part 1, Experiment 2).

| File | Content |
|---|---|
| `part3_runs.csv` | One row per run: method, seed, lr, wd, training loss, validation error, test error, seconds |
| `part3_curves.csv` | One row per epoch and run: validation error/loss, training loss |
| `part3_table.csv` | Final table: test/validation error mean ± std and training loss per method |
| `part3_summary.txt` | All numbers printed by the notebook |
| `part3_fig3.png` | Report figure: validation error and training loss curves, validation error against training loss (small version of the paper's Fig. 3) |
| `part3_mechanism.csv`, `part3_mechanism.png` | Report figure: weight ratio by gradient-scale group |

## Notes

- Compute: free Colab and Kaggle GPUs (T4); every single run is far below 1 hour.
- Checkpointing: Parts 2 and 3 save every finished run to Google Drive (one CSV row per run, plus the final weights in Part 3). Since a single run takes only 70–80 s, a disconnected session loses at most one run, and Run all resumes from the next unfinished run instead of starting over.
