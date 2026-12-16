
import csv
from pathlib import Path

import numpy as np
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


# Training conditions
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


# Unseen corruption families
FAMILIES = {
    "Noise": [
        "shot_noise",
        "impulse_noise",
        "speckle_noise"
    ],
    "Blur": [
        "defocus_blur",
        "glass_blur",
        "motion_blur",
        "zoom_blur"
    ],
    "Weather": [
        "snow",
        "frost",
        "fog",
        "spatter"
    ],
    "Digital": [
        "saturate",
        "elastic_transform",
        "pixelate"
    ]
}

UNSEEN = [
    corruption
    for family in FAMILIES.values()
    for corruption in family
]


# Load Phase 2 results
with open(RESULTS_FILE, newline="") as file:

    rows = [
        row for row in csv.DictReader(file)
        if row["phase"] == "phase2"
    ]


# Index results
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

    results[key] = float(row["accuracy"])


# Validate unseen corruption coverage
expected = {
    (condition, seed, corruption, severity)
    for condition in CONDITIONS
    for seed in SEEDS
    for corruption in UNSEEN
    for severity in SEVERITIES
}

missing = expected - set(results)

if missing:
    raise ValueError(f"Missing results: {missing}")


# Calculate accuracy by seed and severity
def severity_values(condition, corruptions):

    return np.array([
        [
            np.mean([
                results[
                    (condition, seed, corruption, severity)
                ]
                for corruption in corruptions
            ])
            for severity in SEVERITIES
        ]
        for seed in SEEDS
    ])


# Overall unseen severity statistics
severity_means = []
severity_stds = []
summary = []

for condition in CONDITIONS:

    values = severity_values(condition, UNSEEN)

    means = values.mean(axis=0)
    stds = values.std(axis=0, ddof=1)

    severity_means.append(means)
    severity_stds.append(stds)

    # Accuracy reduction from severity 1 to 5
    drops = values[:, 0] - values[:, -1]

    summary.append([
        condition,
        means[0],
        means[-1],
        drops.mean(),
        drops.std(ddof=1),
        stds[-1]
    ])


severity_means = np.array(severity_means)
severity_stds = np.array(severity_stds)


# Save severity accuracy table
with open(
    TABLES_DIR / "severity_accuracy.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "condition",
        "severity",
        "mean_accuracy",
        "std_accuracy",
        "gain_over_baseline_pp"
    ])

    for i, condition in enumerate(CONDITIONS):

        for j, severity in enumerate(SEVERITIES):

            writer.writerow([
                condition,
                severity,
                severity_means[i, j],
                severity_stds[i, j],
                severity_means[i, j]
                - severity_means[0, j]
            ])


# Save severity robustness summary
with open(
    TABLES_DIR / "severity_robustness_summary.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "condition",
        "severity_1_accuracy",
        "severity_5_accuracy",
        "accuracy_drop_pp",
        "accuracy_drop_std",
        "severity_5_std"
    ])

    writer.writerows(summary)


# Calculate corruption-family severity statistics
family_results = {}

for family, corruptions in FAMILIES.items():

    for condition in CONDITIONS:

        values = severity_values(
            condition,
            corruptions
        )

        family_results[(family, condition)] = (
            values.mean(axis=0),
            values.std(axis=0, ddof=1)
        )


# Save corruption-family severity table
with open(
    TABLES_DIR / "family_severity_accuracy.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "family",
        "condition",
        "severity",
        "mean_accuracy",
        "std_accuracy"
    ])

    for family in FAMILIES:

        for condition in CONDITIONS:

            means, stds = family_results[
                (family, condition)
            ]

            for j, severity in enumerate(SEVERITIES):

                writer.writerow([
                    family,
                    condition,
                    severity,
                    means[j],
                    stds[j]
                ])


# Figure 1: Overall unseen corruption severity
fig, ax = plt.subplots(figsize=(10, 6))

for i, label in enumerate(LABELS):

    ax.errorbar(
        SEVERITIES,
        severity_means[i],
        yerr=severity_stds[i],
        marker="o",
        linewidth=2,
        capsize=4,
        label=label
    )

ax.set_xlabel("Corruption Severity")
ax.set_ylabel("Mean Accuracy (%)")
ax.set_xticks(SEVERITIES)
ax.set_ylim(0, 100)

ax.set_title(
    "Model Robustness Across Unseen Corruption Severity"
)

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "severity_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Figure 2: Severity analysis by corruption family
fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10),
    sharex=True,
    sharey=True
)

for ax, family in zip(axes.flat, FAMILIES):

    for condition, label in zip(CONDITIONS, LABELS):

        means, stds = family_results[
            (family, condition)
        ]

        ax.errorbar(
            SEVERITIES,
            means,
            yerr=stds,
            marker="o",
            linewidth=2,
            capsize=3,
            label=label
        )

    ax.set_title(f"{family} Corruptions")
    ax.set_xlabel("Severity")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(SEVERITIES)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)

handles, labels = axes.flat[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=3
)

fig.suptitle(
    "Severity Analysis by Unseen Corruption Family",
    fontsize=15
)

fig.tight_layout(rect=[0, 0.08, 1, 0.95])

fig.savefig(
    FIGURES_DIR / "family_severity_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Figure 3: Performance at maximum severity
fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.bar(
    LABELS,
    severity_means[:, -1],
    yerr=severity_stds[:, -1],
    capsize=5
)

ax.bar_label(bars, fmt="%.2f", padding=6)

ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)

ax.set_title(
    "Model Performance at Maximum Corruption Severity"
)

ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "maximum_severity_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Figure 4: Accuracy degradation
fig, ax = plt.subplots(figsize=(11, 6))

drops = [row[3] for row in summary]
drop_stds = [row[4] for row in summary]

bars = ax.bar(
    LABELS,
    drops,
    yerr=drop_stds,
    capsize=5
)

ax.bar_label(bars, fmt="%.2f", padding=6)

ax.set_ylabel("Accuracy Reduction (Percentage Points)")

ax.set_title(
    "Accuracy Degradation from Severity 1 to Severity 5"
)

ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "severity_accuracy_degradation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Display results
print("\nCorruption Severity Analysis")
print("=" * 85)

print(f"Unseen corruption types: {len(UNSEEN)}")
print(f"Severity levels: {len(SEVERITIES)}")
print(f"Validated measurements: {len(expected)}")

print("-" * 85)

print(
    f"{'Model':<25}"
    f"{'Level 1 (%)':>15}"
    f"{'Level 5 (%)':>15}"
    f"{'Drop (pp)':>15}"
)

for label, row in zip(LABELS, summary):

    print(
        f"{label:<25}"
        f"{row[1]:>15.2f}"
        f"{row[2]:>15.2f}"
        f"{row[3]:>15.2f}"
    )

print("=" * 85)


# Identify strongest models
best_severe = np.argmax(severity_means[:, -1])
smallest_drop = np.argmin(drops)

print(
    "\nBest model at severity 5:",
    LABELS[best_severe]
)

print(
    "Model with smallest accuracy drop:",
    LABELS[smallest_drop]
)

print("\nFigures saved to:", FIGURES_DIR)
print("Tables saved to:", TABLES_DIR)
print("\nSeverity analysis completed successfully.")
