
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Project paths
ROOT = Path(__file__).resolve().parents[2]

RESULTS_FILE = (
    ROOT / "phase2_results" / "20261214_011948" / "runs.csv"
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

MODEL_LABELS = [
    "Baseline",
    "Gaussian Noise",
    "Gaussian Blur",
    "Brightness/Contrast",
    "JPEG Compression"
]


# Test conditions
TEST_COLUMNS = [
    "test_clean",
    "test_noise",
    "test_blur",
    "test_brightness",
    "test_compression"
]

TEST_LABELS = [
    "Clean",
    "Noise",
    "Blur",
    "Brightness",
    "JPEG"
]


# Load experiment results
with open(RESULTS_FILE, newline="") as file:
    rows = list(csv.DictReader(file))


# Calculate mean and standard deviation across seeds
mean_matrix = []
std_matrix = []
summary = []

for condition in CONDITIONS:

    selected = [
        row for row in rows
        if row["condition"] == condition
    ]

    seeds = sorted(int(row["seed"]) for row in selected)

    if seeds != [0, 1, 2]:
        raise ValueError(
            f"Unexpected seeds for {condition}: {seeds}"
        )

    values = np.array([
        [float(row[column]) for column in TEST_COLUMNS]
        for row in selected
    ])

    means = values.mean(axis=0)
    stds = values.std(axis=0, ddof=1)

    mean_matrix.append(means)
    std_matrix.append(stds)

    # Average accuracy across four corrupted test sets
    corrupted_per_seed = values[:, 1:].mean(axis=1)

    summary.append([
        condition,
        means[0],
        stds[0],
        corrupted_per_seed.mean(),
        corrupted_per_seed.std(ddof=1),
        means[1:].min()
    ])


mean_matrix = np.array(mean_matrix)
std_matrix = np.array(std_matrix)


# Improvement relative to baseline in percentage points
improvement_matrix = mean_matrix - mean_matrix[0]


# Save matrices as CSV files
def save_matrix(filename, matrix):

    with open(TABLES_DIR / filename, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Training Condition"] + TEST_LABELS)

        for label, row in zip(MODEL_LABELS, matrix):
            writer.writerow(
                [label] + [round(value, 4) for value in row]
            )


save_matrix("accuracy_matrix.csv", mean_matrix)

save_matrix("std_matrix.csv", std_matrix)

save_matrix("improvement_matrix.csv", improvement_matrix)


# Save robustness summary
with open(
    TABLES_DIR / "robustness_summary.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "condition",
        "clean_accuracy",
        "clean_std",
        "mean_corrupted_accuracy",
        "corrupted_std",
        "worst_corruption_mean_accuracy"
    ])

    writer.writerows(summary)


# Figure 1: Accuracy heatmap
fig, ax = plt.subplots(figsize=(10, 6))

image = ax.imshow(
    mean_matrix,
    cmap="YlGnBu",
    vmin=0,
    vmax=100
)

ax.set_xticks(range(len(TEST_LABELS)))
ax.set_xticklabels(TEST_LABELS)

ax.set_yticks(range(len(MODEL_LABELS)))
ax.set_yticklabels(MODEL_LABELS)

for i in range(len(CONDITIONS)):
    for j in range(len(TEST_COLUMNS)):

        value = mean_matrix[i, j]

        ax.text(
            j,
            i,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="white" if value > 70 else "black"
        )

ax.set_xlabel("Test Corruption")
ax.set_ylabel("Training Augmentation")

ax.set_title(
    "Cross-Corruption Classification Accuracy"
)

fig.colorbar(image, ax=ax, label="Accuracy (%)")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "accuracy_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Figure 2: Improvement over baseline heatmap
fig, ax = plt.subplots(figsize=(10, 6))

limit = max(
    abs(improvement_matrix.min()),
    abs(improvement_matrix.max())
)

image = ax.imshow(
    improvement_matrix,
    cmap="RdBu",
    vmin=-limit,
    vmax=limit
)

ax.set_xticks(range(len(TEST_LABELS)))
ax.set_xticklabels(TEST_LABELS)

ax.set_yticks(range(len(MODEL_LABELS)))
ax.set_yticklabels(MODEL_LABELS)

for i in range(len(CONDITIONS)):
    for j in range(len(TEST_COLUMNS)):

        value = improvement_matrix[i, j]

        ax.text(
            j,
            i,
            f"{value:+.2f}",
            ha="center",
            va="center",
            color=(
                "white"
                if abs(value) > limit * 0.6
                else "black"
            )
        )

ax.set_xlabel("Test Corruption")
ax.set_ylabel("Training Augmentation")

ax.set_title("Accuracy Improvement Over Baseline")

fig.colorbar(
    image,
    ax=ax,
    label="Improvement (percentage points)"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "improvement_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Figure 3: Clean versus corrupted accuracy
clean_means = [row[1] for row in summary]
clean_stds = [row[2] for row in summary]

corrupted_means = [row[3] for row in summary]
corrupted_stds = [row[4] for row in summary]

x = np.arange(len(CONDITIONS))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    x - width / 2,
    clean_means,
    width,
    yerr=clean_stds,
    capsize=4,
    label="Clean Accuracy"
)

ax.bar(
    x + width / 2,
    corrupted_means,
    width,
    yerr=corrupted_stds,
    capsize=4,
    label="Mean Corrupted Accuracy"
)

ax.set_xticks(x)

ax.set_xticklabels(
    MODEL_LABELS,
    rotation=15,
    ha="right"
)

ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)

ax.set_title(
    "Clean Accuracy vs. Corruption Robustness"
)

ax.legend()

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.3
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "clean_vs_corrupted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Display results
print("\nCross-Corruption Analysis")
print("=" * 75)

print(
    f"{'Model':<25}"
    f"{'Clean (%)':>12}"
    f"{'Corrupted (%)':>18}"
    f"{'Worst (%)':>15}"
)

print("-" * 75)

for label, row in zip(MODEL_LABELS, summary):

    print(
        f"{label:<25}"
        f"{row[1]:>12.2f}"
        f"{row[3]:>18.2f}"
        f"{row[5]:>15.2f}"
    )

print("=" * 75)

print("\nFigures saved to:", FIGURES_DIR)
print("Tables saved to:", TABLES_DIR)
print("\nAnalysis completed successfully.")
