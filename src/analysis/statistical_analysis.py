
import csv
from pathlib import Path

import numpy as np
from scipy import stats

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Project paths
ROOT = Path(__file__).resolve().parents[2]

RESULTS_FILE = (
    ROOT
    / "phase2_results"
    / "20261214_011948"
    / "cifar10c_accuracy.csv"
)

FIGURES_DIR = ROOT / "analysis_results" / "figures"
TABLES_DIR = ROOT / "analysis_results" / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


# Experimental configuration
CONDITIONS = [
    "baseline",
    "noise",
    "blur",
    "brightness",
    "compression"
]

LABELS = [
    "Baseline",
    "Gaussian Noise",
    "Gaussian Blur",
    "Brightness/Contrast",
    "JPEG Compression"
]

SEEDS = [0, 1, 2]
SEVERITIES = [1, 2, 3, 4, 5]

UNSEEN = [
    "shot_noise",
    "impulse_noise",
    "speckle_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "spatter",
    "saturate",
    "elastic_transform",
    "pixelate"
]


# Load Phase 2 evaluation results
with open(RESULTS_FILE, newline="") as file:

    rows = [
        row for row in csv.DictReader(file)
        if row["phase"] == "phase2"
    ]


# Index experimental results
results = {}

for row in rows:

    key = (
        row["condition"],
        int(row["seed"]),
        row["corruption"],
        int(row["severity"])
    )

    if key in results:
        raise ValueError(f"Duplicate result: {key}")

    accuracy = float(row["accuracy"])

    if not np.isfinite(accuracy) or not 0 <= accuracy <= 100:
        raise ValueError(f"Invalid accuracy: {key}")

    results[key] = accuracy


# Validate required measurements
expected = {
    (condition, seed, corruption, severity)
    for condition in CONDITIONS
    for seed in SEEDS
    for corruption in UNSEEN
    for severity in SEVERITIES
}

missing = expected - set(results)

if missing:
    raise ValueError(f"Missing measurements: {missing}")


# Calculate unseen accuracy separately for each seed
def seed_averages(condition):

    return np.array([
        np.mean([
            results[
                (condition, seed, corruption, severity)
            ]
            for corruption in UNSEEN
            for severity in SEVERITIES
        ])
        for seed in SEEDS
    ])


seed_results = {
    condition: seed_averages(condition)
    for condition in CONDITIONS
}

baseline = seed_results["baseline"]
baseline_mean = baseline.mean()


# Save individual seed results
with open(
    TABLES_DIR / "seed_accuracy_comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "condition",
        "seed",
        "unseen_accuracy",
        "gain_over_baseline_pp"
    ])

    for condition in CONDITIONS:

        values = seed_results[condition]

        for i, seed in enumerate(SEEDS):

            writer.writerow([
                condition,
                seed,
                values[i],
                values[i] - baseline[i]
            ])


# Calculate 95% confidence interval
def confidence_interval(values):

    mean = values.mean()
    std = values.std(ddof=1)

    critical = stats.t.ppf(
        0.975,
        df=len(values) - 1
    )

    margin = critical * std / np.sqrt(len(values))

    return mean - margin, mean + margin


# Holm correction for multiple comparisons
def holm_correction(p_values):

    p_values = np.asarray(p_values)
    order = np.argsort(p_values)

    adjusted = np.empty(len(p_values))

    running_max = 0.0

    for rank, index in enumerate(order):

        value = (
            len(p_values) - rank
        ) * p_values[index]

        running_max = max(running_max, value)

        adjusted[index] = min(running_max, 1.0)

    return adjusted


# Statistical comparisons
summary = []
raw_p_values = []

for condition in CONDITIONS[1:]:

    values = seed_results[condition]

    # Paired accuracy improvements
    gains = values - baseline

    mean_gain = gains.mean()
    gain_std = gains.std(ddof=1)

    lower, upper = confidence_interval(gains)

    # Relative reduction in classification error
    baseline_error = 100 - baseline_mean
    model_error = 100 - values.mean()

    error_reduction = (
        (baseline_error - model_error)
        / baseline_error
    ) * 100

    # Paired t-test across the three seeds
    test = stats.ttest_rel(values, baseline)

    raw_p_values.append(float(test.pvalue))

    summary.append({
        "condition": condition,
        "mean_accuracy": values.mean(),
        "accuracy_std": values.std(ddof=1),
        "mean_gain_pp": mean_gain,
        "gain_std": gain_std,
        "ci_lower": lower,
        "ci_upper": upper,
        "relative_error_reduction": error_reduction,
        "improved_seeds": int(np.sum(gains > 0)),
        "p_value": float(test.pvalue)
    })


# Adjust p-values for four comparisons
adjusted_p_values = holm_correction(raw_p_values)

for row, adjusted in zip(
    summary,
    adjusted_p_values
):

    row["holm_adjusted_p"] = adjusted

    row["significant_at_0_05"] = (
        adjusted < 0.05
    )


# Save statistical summary
with open(
    TABLES_DIR / "statistical_summary.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)


# Figure 1: Individual seed accuracy
fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(CONDITIONS))

for i, condition in enumerate(CONDITIONS):

    values = seed_results[condition]

    ax.scatter(
        np.full(len(SEEDS), i),
        values,
        s=65,
        alpha=0.8,
        zorder=3
    )

    ax.errorbar(
        i,
        values.mean(),
        yerr=values.std(ddof=1),
        fmt="D",
        color="black",
        capsize=5,
        zorder=4
    )

ax.set_xticks(x)
ax.set_xticklabels(LABELS, rotation=15)

ax.set_ylabel("Mean Unseen Accuracy (%)")

ax.set_title(
    "Consistency Across Three Training Seeds"
)

ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "seed_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Figure 2: Accuracy gains with confidence intervals
gains = np.array([
    row["mean_gain_pp"]
    for row in summary
])

lower_errors = np.array([
    row["mean_gain_pp"] - row["ci_lower"]
    for row in summary
])

upper_errors = np.array([
    row["ci_upper"] - row["mean_gain_pp"]
    for row in summary
])

fig, ax = plt.subplots(figsize=(10, 6))

ax.errorbar(
    gains,
    np.arange(len(summary)),
    xerr=[lower_errors, upper_errors],
    fmt="o",
    markersize=8,
    capsize=5
)

ax.axvline(
    0,
    linestyle="--",
    color="gray"
)

ax.set_yticks(range(len(summary)))
ax.set_yticklabels(LABELS[1:])

ax.set_xlabel(
    "Accuracy Gain Over Baseline (Percentage Points)"
)

ax.set_title(
    "Paired Accuracy Gains with 95% Confidence Intervals"
)

ax.grid(axis="x", alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "accuracy_gain_confidence_intervals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Figure 3: Relative classification error reduction
error_reductions = [
    row["relative_error_reduction"]
    for row in summary
]

fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.bar(
    LABELS[1:],
    error_reductions
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=5
)

ax.axhline(0, color="gray", linewidth=1)

ax.set_ylabel("Relative Error Reduction (%)")

ax.set_title(
    "Classification Error Reduction on Unseen Corruptions"
)

ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "relative_error_reduction.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Display final results
print("\nStatistical Robustness Analysis")
print("=" * 105)

print(f"Baseline unseen accuracy: {baseline_mean:.2f}%")
print(f"Validated measurements: {len(expected)}")
print(f"Training seeds per condition: {len(SEEDS)}")

print("-" * 105)

print(
    f"{'Model':<25}"
    f"{'Gain (pp)':>12}"
    f"{'Error Red. (%)':>17}"
    f"{'Seeds Improved':>17}"
    f"{'Adjusted p':>15}"
)

for label, row in zip(LABELS[1:], summary):

    print(
        f"{label:<25}"
        f"{row['mean_gain_pp']:>12.2f}"
        f"{row['relative_error_reduction']:>17.2f}"
        f"{row['improved_seeds']:>15}/3"
        f"{row['holm_adjusted_p']:>15.6f}"
    )

print("=" * 105)

print("\nNote: Statistical tests are exploratory")
print("because only three training seeds are available.")

print("\nFigures saved to:", FIGURES_DIR)
print("Tables saved to:", TABLES_DIR)

print("\nStatistical analysis completed successfully.")
