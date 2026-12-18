
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from analysis_common import create_context, read_result_rows

CONTEXT = create_context(
    "Analyze accuracy on seen and unseen CIFAR-10-C corruptions.")
CONDITIONS = CONTEXT.conditions
LABELS = CONTEXT.labels
SEEDS = CONTEXT.seeds
FIGURES_DIR = CONTEXT.figures_dir
TABLES_DIR = CONTEXT.tables_dir


SEEN = [
    "gaussian_noise",
    "gaussian_blur",
    "brightness",
    "contrast",
    "jpeg_compression"
]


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

SEVERITIES = [1, 2, 3, 4, 5]


rows = [
    row for row in read_result_rows(CONTEXT, "cifar10c_accuracy.csv")
    if row["phase"] == "phase2"
]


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


expected = {
    (condition, seed, corruption, severity)
    for condition in CONDITIONS
    for seed in SEEDS
    for corruption in SEEN + UNSEEN
    for severity in SEVERITIES
}

if set(results) != expected:
    raise ValueError(
        f"Missing results: {expected - set(results)}\n"
        f"Unexpected results: {set(results) - expected}"
    )


def seed_averages(condition, corruptions):

    return np.array([
        np.mean([
            results[(condition, seed, corruption, severity)]
            for corruption in corruptions
            for severity in SEVERITIES
        ])
        for seed in SEEDS
    ])


summary = []

baseline_mean = seed_averages(
    "baseline", UNSEEN
).mean()

for condition in CONDITIONS:

    seen = seed_averages(condition, SEEN)
    unseen = seed_averages(condition, UNSEEN)

    overall = seed_averages(
        condition, SEEN + UNSEEN
    )

    summary.append([
        condition,
        seen.mean(),
        seen.std(ddof=1),
        unseen.mean(),
        unseen.std(ddof=1),
        overall.mean(),
        overall.std(ddof=1),
        unseen.mean() - baseline_mean
    ])


with open(
    TABLES_DIR / "unseen_corruption_summary.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "condition",
        "seen_mean",
        "seen_std",
        "unseen_mean",
        "unseen_std",
        "overall_mean",
        "overall_std",
        "unseen_gain_over_baseline_pp"
    ])

    writer.writerows(summary)


corruption_matrix = np.array([
    [
        seed_averages(condition, [corruption]).mean()
        for corruption in UNSEEN
    ]
    for condition in CONDITIONS
])


with open(
    TABLES_DIR / "unseen_corruption_matrix.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(["condition"] + UNSEEN)

    for condition, row in zip(
        CONDITIONS, corruption_matrix
    ):
        writer.writerow([condition] + list(row))


family_means = []
family_stds = []

for condition in CONDITIONS:

    means = []
    stds = []

    for corruptions in FAMILIES.values():

        values = seed_averages(condition, corruptions)

        means.append(values.mean())
        stds.append(values.std(ddof=1))

    family_means.append(means)
    family_stds.append(stds)

family_means = np.array(family_means)
family_stds = np.array(family_stds)


with open(
    TABLES_DIR / "corruption_family_summary.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "condition",
        "family",
        "mean_accuracy",
        "std_accuracy"
    ])

    for i, condition in enumerate(CONDITIONS):

        for j, family in enumerate(FAMILIES):

            writer.writerow([
                condition,
                family,
                family_means[i, j],
                family_stds[i, j]
            ])


means = [row[3] for row in summary]
stds = [row[4] for row in summary]

fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.bar(
    LABELS,
    means,
    yerr=stds,
    capsize=5
)

ax.bar_label(bars, fmt="%.2f", padding=6)

ax.axhline(
    baseline_mean,
    linestyle="--",
    label="Baseline accuracy"
)

ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)

ax.set_title(
    "Generalization to 14 Unseen Corruptions"
)

ax.tick_params(axis="x", rotation=35)
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "unseen_corruption_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


x = np.arange(len(CONDITIONS))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    x - width / 2,
    [row[1] for row in summary],
    width,
    yerr=[row[2] for row in summary],
    capsize=4,
    label="Seen Corruptions"
)

ax.bar(
    x + width / 2,
    [row[3] for row in summary],
    width,
    yerr=[row[4] for row in summary],
    capsize=4,
    label="Unseen Corruptions"
)

ax.set_xticks(x)
ax.set_xticklabels(LABELS, rotation=35, ha="right")

ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)

ax.set_title(
    "Seen vs. Unseen Corruption Performance"
)

ax.legend(ncol=3)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "seen_vs_unseen_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


fig, ax = plt.subplots(figsize=(17, 6))

image = ax.imshow(
    corruption_matrix,
    cmap="YlGnBu",
    vmin=0,
    vmax=100
)

ax.set_xticks(range(len(UNSEEN)))

ax.set_xticklabels(
    [name.replace("_", " ").title() for name in UNSEEN],
    rotation=45,
    ha="right"
)

ax.set_yticks(range(len(LABELS)))
ax.set_yticklabels(LABELS)

for i in range(len(CONDITIONS)):

    for j in range(len(UNSEEN)):

        value = corruption_matrix[i, j]

        ax.text(
            j,
            i,
            f"{value:.1f}",
            ha="center",
            va="center",
            color="white" if value > 70 else "black"
        )

ax.set_xlabel("Unseen Test Corruption")
ax.set_ylabel("Training Augmentation")

ax.set_title(
    "Accuracy Across Individual Unseen Corruptions"
)

fig.colorbar(image, ax=ax, label="Accuracy (%)")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "unseen_corruption_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


x = np.arange(len(FAMILIES))
width = 0.8 / len(CONDITIONS)

fig, ax = plt.subplots(figsize=(14, 6))

for i, label in enumerate(LABELS):

    ax.bar(
        x + (i - (len(CONDITIONS) - 1) / 2) * width,
        family_means[i],
        width,
        yerr=family_stds[i],
        capsize=3,
        label=label
    )

ax.set_xticks(x)
ax.set_xticklabels(list(FAMILIES))

ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)

ax.set_title(
    "Robustness Across Unseen Corruption Families"
)

ax.legend(ncol=3)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "corruption_family_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


print("\nUnseen Corruption Analysis")
print("=" * 85)

print(f"Phase 2 measurements: {len(rows)}")
print(f"Seen corruption types: {len(SEEN)}")
print(f"Unseen corruption types: {len(UNSEEN)}")

print("-" * 85)

print(
    f"{'Model':<25}"
    f"{'Seen (%)':>12}"
    f"{'Unseen (%)':>14}"
    f"{'Std':>10}"
    f"{'Gain (pp)':>12}"
)

for label, row in zip(LABELS, summary):

    print(
        f"{label:<25}"
        f"{row[1]:>12.2f}"
        f"{row[3]:>14.2f}"
        f"{row[4]:>10.2f}"
        f"{row[7]:>+12.2f}"
    )

print("=" * 85)

print("\nFigures saved to:", FIGURES_DIR)
print("Tables saved to:", TABLES_DIR)
print("\nUnseen corruption analysis completed.")
