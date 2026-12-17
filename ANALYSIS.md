# ECE1553 – Robustness Analysis

## 1. Objective

The objective of this analysis is to evaluate and compare the robustness of ResNet-18 models trained using different data augmentation techniques.

The analysis investigates how different training augmentations affect performance on clean images, corrupted images, previously unseen corruptions and different corruption severity levels.

The five model configurations considered are:

- Baseline
- Gaussian Noise
- Gaussian Blur
- Brightness/Contrast
- JPEG Compression

## 2. Experimental Setup

The analysis uses the existing Phase 2 experimental results. No additional model training was performed as part of this contribution.

Each model configuration was trained using three random seeds (0, 1 and 2) for 40 epochs.

All five configurations used standard random cropping and horizontal flipping. Each augmented configuration additionally applied its respective corruption augmentation with a probability of 0.5. The baseline did not apply any additional corruption augmentation.

The primary input files are located in:

`phase2_results/20261214_011948/`

These include:

- `runs.csv`: Model performance on clean and internally generated corrupted test sets.
- `cifar10c_accuracy.csv`: Model accuracy across CIFAR-10-C corruptions and severity levels.
- `*_history.json`: Training and validation metrics recorded during training.

The analysis focuses on Phase 2 because it provides a controlled comparison across augmentation configurations and multiple random seeds.

## 3. Implementation

Five independent Python analysis scripts were implemented inside `src/analysis/`.

Unless otherwise specified, plotted values represent means across three training seeds, and error bars and shaded regions represent one sample standard deviation across those seeds. The accuracy gain confidence interval figure instead shows unadjusted 95% confidence intervals for paired gains relative to the baseline.

### 3.1 Cross-Corruption Performance Comparison

**File:** `src/analysis/transfer_matrix.py`

This script compares the performance of all five model configurations across the clean and four internally generated corrupted test sets.

The analysis calculates:

- Mean accuracy across three random seeds.
- Sample standard deviation.
- Accuracy improvement relative to the baseline.
- Mean corrupted accuracy.
- Worst-corruption accuracy.

**Generated figures:**

- `accuracy_heatmap.png`
- `improvement_heatmap.png`
- `clean_vs_corrupted.png`

**Generated tables:**

- `accuracy_matrix.csv`
- `improvement_matrix.csv`
- `robustness_summary.csv`
- `std_matrix.csv`

**Results:**

| Model | Clean Accuracy (%) | Mean Corrupted Accuracy (%) | Worst Corruption Accuracy (%) |
|---|---:|---:|---:|
| Baseline | 91.92 | 64.14 | 26.16 |
| Gaussian Noise | 90.88 | 84.68 | 76.47 |
| Gaussian Blur | 91.54 | 75.15 | 41.20 |
| Brightness/Contrast | 91.93 | 65.73 | 26.43 |
| JPEG Compression | 90.03 | 81.22 | 69.51 |

Gaussian noise achieved the highest mean corrupted accuracy and worst-corruption accuracy. JPEG compression achieved the second-highest mean corrupted accuracy.

Brightness/contrast augmentation maintained clean accuracy but provided relatively limited robustness improvement.

### 3.2 Unseen Corruption Analysis

**File:** `src/analysis/unseen_corruptions.py`

This script evaluates the ability of each model to generalize to corruption types that were not explicitly included in the training augmentation configurations.

The CIFAR-10-C evaluation in this project contains 19 corruption types evaluated at five severity levels.

Five corruption types overlap with the training augmentation configurations:

- Gaussian noise
- Gaussian blur
- Brightness
- Contrast
- JPEG compression

The remaining 14 corruption types are treated as a common unseen evaluation set for all models. In the seen-versus-unseen comparison, "seen" refers to corruption types that overlap with any of the training augmentation configurations, not types that every model encountered during training.

These are grouped into four families:

| Family | Corruptions |
|---|---|
| Noise | Shot noise, impulse noise, speckle noise |
| Blur | Defocus blur, glass blur, motion blur, zoom blur |
| Weather | Snow, frost, fog, spatter |
| Digital | Saturate, elastic transform, pixelate |

The analysis calculates mean accuracy across corruption types, severity levels and random seeds.

**Generated figures:**

- `unseen_corruption_accuracy.png`
- `seen_vs_unseen_accuracy.png`
- `unseen_corruption_heatmap.png`
- `corruption_family_comparison.png`

**Generated tables:**

- `unseen_corruption_summary.csv`
- `unseen_corruption_matrix.csv`
- `corruption_family_summary.csv`

**Results:**

| Model | Unseen Accuracy (%) | Standard Deviation | Gain over Baseline (pp) |
|---|---:|---:|---:|
| Baseline | 71.19 | 0.14 | 0.00 |
| Gaussian Noise | 82.60 | 0.18 | 11.41 |
| Gaussian Blur | 79.40 | 0.39 | 8.21 |
| Brightness/Contrast | 72.39 | 0.17 | 1.19 |
| JPEG Compression | 80.55 | 0.32 | 9.36 |

Gaussian noise achieved the highest average accuracy on unseen corruptions, followed by JPEG compression and Gaussian blur.

These results demonstrate that the benefits of training augmentation can extend beyond the specific corruption used during training.

**Highest mean accuracy by unseen corruption family:**

| Corruption Family | Best-Performing Configuration | Mean Accuracy (%) |
|---|---|---:|
| Noise | Gaussian Noise | 87.98 |
| Blur | Gaussian Blur | 82.24 |
| Weather | Gaussian Blur | 83.22 |
| Digital | JPEG Compression | 84.23 |

The results suggest that training augmentations may transfer particularly well to related corruption families. Gaussian noise and Gaussian blur achieved the highest observed mean accuracies in the noise and blur families, respectively. JPEG compression achieved the highest observed mean in the digital family, although its advantage over Gaussian blur was small.

These are descriptive patterns, not evidence of statistically significant differences between augmentation methods or a directly measured frequency or visual similarity mechanism.

### 3.3 Corruption Severity Analysis

**File:** `src/analysis/severity_analysis.py`

This script investigates how model performance changes as corruption severity increases from level 1 to level 5.

The analysis uses the same 14 unseen corruption types.

The following measurements are calculated:

- Mean accuracy at each severity level.
- Standard deviation across random seeds.
- Accuracy degradation between severity levels 1 and 5.
- Accuracy at maximum corruption severity.
- Severity-dependent performance across corruption families.

**Generated figures:**

- `severity_accuracy.png`
- `family_severity_comparison.png`
- `maximum_severity_accuracy.png`
- `severity_accuracy_degradation.png`

**Generated tables:**

- `severity_accuracy.csv`
- `severity_robustness_summary.csv`
- `family_severity_accuracy.csv`

**Results:**

| Model | Severity 1 (%) | Severity 5 (%) | Accuracy Drop (pp) |
|---|---:|---:|---:|
| Baseline | 84.27 | 54.89 | 29.38 |
| Gaussian Noise | 88.05 | 74.56 | 13.49 |
| Gaussian Blur | 87.46 | 68.66 | 18.80 |
| Brightness/Contrast | 84.61 | 56.91 | 27.69 |
| JPEG Compression | 87.33 | 70.53 | 16.80 |

Gaussian noise achieved the highest accuracy at maximum corruption severity and the smallest accuracy degradation among all five configurations.

This indicates that its robustness benefits remain substantial even under stronger image corruptions.

The complete severity results for all five severity levels are available in the generated CSV tables.

### 3.4 Statistical Analysis

**File:** `src/analysis/statistical_analysis.py`

This script evaluates the consistency of robustness improvements across the three training seeds.

The analysis includes:

- Seed-level accuracy comparisons.
- Paired accuracy improvements relative to the baseline.
- Relative error reduction.
- Paired t-tests.
- Unadjusted 95% confidence intervals for paired accuracy gains.
- Holm correction for multiple hypothesis tests.

Relative error reduction is calculated as:

`(Baseline Error - Model Error) / Baseline Error × 100`

**Generated figures:**

- `seed_accuracy_comparison.png`
- `accuracy_gain_confidence_intervals.png`
- `relative_error_reduction.png`

**Generated tables:**

- `seed_accuracy_comparison.csv`
- `statistical_summary.csv`

**Results:**

| Model | Accuracy Gain (pp) | Relative Error Reduction (%) | Improved Seeds | Holm-adjusted p-value |
|---|---:|---:|---:|---:|
| Gaussian Noise | 11.41 | 39.61 | 3/3 | 0.000885 |
| Gaussian Blur | 8.21 | 28.48 | 3/3 | 0.002704 |
| Brightness/Contrast | 1.19 | 4.15 | 3/3 | 0.015575 |
| JPEG Compression | 9.36 | 32.50 | 3/3 | 0.001986 |

All four augmentation configurations improved mean unseen-corruption accuracy across all three seeds.

Gaussian noise provided the largest relative error reduction.

However, the statistical tests should be interpreted cautiously because only three training seeds were available. The results provide exploratory evidence rather than definitive statistical conclusions.

### 3.5 Training Performance Analysis

**File:** `src/analysis/training_curves.py`

This script analyzes the training histories of all 15 Phase 2 models.

Each training history contains 40 epochs, resulting in 600 epoch-level records.

The analysis compares:

- Training loss.
- Validation loss.
- Validation accuracy.
- Best mean validation accuracy.
- Epoch at which mean validation accuracy first reaches 85%.
- Final training-validation loss gap.

**Generated figures:**

- `training_loss_curves.png`
- `validation_loss_curves.png`
- `validation_accuracy_curves.png`
- `training_validation_loss_comparison.png`
- `final_validation_accuracy.png`

**Generated tables:**

- `training_epoch_statistics.csv`
- `training_convergence_summary.csv`

**Results:**

| Model | Final Validation Accuracy (%) | Best Mean Validation Accuracy (%) | Best Epoch | First Epoch at 85% |
|---|---:|---:|---:|---:|
| Baseline | 91.82 | 91.82 | 40 | 11 |
| Gaussian Noise | 90.54 | 90.62 | 37 | 13 |
| Gaussian Blur | 91.71 | 91.71 | 40 | 12 |
| Brightness/Contrast | 91.98 | 91.98 | 39 | 11 |
| JPEG Compression | 90.11 | 90.22 | 38 | 13 |

Gaussian noise and JPEG compression required slightly more epochs to reach the selected validation accuracy threshold.

Although these models achieved slightly lower clean validation accuracy, they provided stronger robustness against unseen corruptions.

The training-validation loss gap is reported descriptively because training and validation image distributions differ when augmentation is applied.

## 4. Reproducing the Analysis

The analysis scripts use existing experimental results and do not require GPU resources or model retraining.

### Dependencies

- Python
- NumPy
- Matplotlib
- SciPy

Run the following commands from the project root:

```bash
python src/analysis/transfer_matrix.py
python src/analysis/unseen_corruptions.py
python src/analysis/severity_analysis.py
python src/analysis/statistical_analysis.py
python src/analysis/training_curves.py
```

The scripts generate their outputs inside:

```text
analysis_results/
    figures/
    tables/
```

The scripts currently reference the Phase 2 experiment directory `20261214_011948`. This path must be updated if a different experiment is analyzed.

## 5. Summary of Deliverables

| Analysis | Python Scripts | Figures | CSV Tables |
|---|---:|---:|---:|
| Cross-corruption comparison | 1 | 3 | 4 |
| Unseen corruption analysis | 1 | 4 | 3 |
| Severity analysis | 1 | 4 | 3 |
| Statistical analysis | 1 | 3 | 2 |
| Training performance analysis | 1 | 5 | 2 |
| **Total** | **5** | **19** | **14** |

## 6. Key Findings

1. Gaussian noise achieved the highest mean accuracy on both internally generated corrupted test sets and unseen CIFAR-10-C corruptions.

2. JPEG compression provided substantial cross-corruption robustness, achieving the second-highest unseen-corruption accuracy.

3. Gaussian blur improved robustness while maintaining clean accuracy relatively close to the baseline.

4. Brightness/contrast augmentation provided limited average robustness improvement despite maintaining strong clean accuracy.

5. Gaussian noise maintained the strongest performance at maximum unseen corruption severity among the augmented models.

6. All augmentation configurations improved mean unseen-corruption accuracy across the three evaluated training seeds.

7. Clean-image accuracy alone is insufficient to evaluate model robustness.

## 7. Limitations and Future Work

The analysis has the following limitations:

- Only three training seeds were evaluated.
- Experiments were limited to CIFAR-10 and ResNet-18.
- Only selected augmentation configurations and strengths were investigated.
- The statistical tests rely on assumptions that are difficult to verify with three seeds.
- Corruption families contain different numbers and types of corruptions.
- The analysis identifies empirical robustness patterns but does not establish causal mechanisms.
- Direct frequency-domain and image-level visual similarity analysis was not completed because the corrupted image dataset was unavailable on the analysis server and retrieval attempts were unsuccessful.

Future work could investigate Fourier-domain properties, structural similarity, additional augmentation strengths, combinations of augmentations and other model architectures.

## 8. Conclusion

The experimental results indicate that training-time data augmentation can substantially improve robustness against previously unseen image corruptions.

Among the evaluated configurations, Gaussian noise provides the strongest overall robustness, followed by JPEG compression and Gaussian blur.

The results also highlight a trade-off between clean-image performance and corruption robustness. Models with slightly lower clean accuracy can achieve substantially better performance under corrupted conditions.

The analysis provides empirical evidence for cross-corruption generalization, while further investigation is required to establish the underlying mechanisms responsible for these improvements.