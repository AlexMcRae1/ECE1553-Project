
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Project paths
ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    ROOT / "phase2_results" / "20261214_011948"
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
EPOCHS = np.arange(1, 41)

METRICS = [
    "train_loss",
    "val_loss",
    "val_acc",
    "lr"
]


# Load all training histories
histories = {}

for condition in CONDITIONS:

    for seed in SEEDS:

        filename = (
            f"{condition}_seed{seed}_history.json"
        )

        path = RESULTS_DIR / filename

        with open(path) as file:
            history = json.load(file)

        epochs = [
            int(row["epoch"])
            for row in history
        ]

        # Validate all 40 epochs
        if epochs != EPOCHS.tolist():
            raise ValueError(
                f"Unexpected epochs in {filename}"
            )

        metrics = {}

        for metric in METRICS:

            values = np.array([
                float(row[metric])
                for row in history
            ])

            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"Invalid {metric} in {filename}"
                )

            # Convert validation accuracy to percentage
            if metric == "val_acc":

                if np.any(
                    (values < 0) | (values > 1)
                ):
                    raise ValueError(
                        f"Invalid accuracy in {filename}"
                    )

                values = values * 100

            metrics[metric] = values

        histories[(condition, seed)] = metrics


# Calculate mean and standard deviation
# across the three training seeds
aggregated = {}

for condition in CONDITIONS:

    for metric in METRICS:

        values = np.array([
            histories[(condition, seed)][metric]
            for seed in SEEDS
        ])

        aggregated[(condition, metric)] = (
            values.mean(axis=0),
            values.std(axis=0, ddof=1)
        )


# Save epoch-level statistics
with open(
    TABLES_DIR / "training_epoch_statistics.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "condition",
        "epoch",
        "train_loss_mean",
        "train_loss_std",
        "val_loss_mean",
        "val_loss_std",
        "val_accuracy_mean",
        "val_accuracy_std",
        "learning_rate_mean"
    ])

    for condition in CONDITIONS:

        train_mean, train_std = aggregated[
            (condition, "train_loss")
        ]

        val_mean, val_std = aggregated[
            (condition, "val_loss")
        ]

        acc_mean, acc_std = aggregated[
            (condition, "val_acc")
        ]

        lr_mean, _ = aggregated[
            (condition, "lr")
        ]

        for i, epoch in enumerate(EPOCHS):

            writer.writerow([
                condition,
                epoch,
                train_mean[i],
                train_std[i],
                val_mean[i],
                val_std[i],
                acc_mean[i],
                acc_std[i],
                lr_mean[i]
            ])


# Function to generate training curves
def plot_metric(
    metric,
    ylabel,
    title,
    filename
):

    fig, ax = plt.subplots(figsize=(11, 6))

    for condition, label in zip(
        CONDITIONS, LABELS
    ):

        means, stds = aggregated[
            (condition, metric)
        ]

        line, = ax.plot(
            EPOCHS,
            means,
            linewidth=2,
            label=label
        )

        # Shaded area represents one standard deviation
        ax.fill_between(
            EPOCHS,
            means - stds,
            means + stds,
            color=line.get_color(),
            alpha=0.15
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# Figure 1: Training loss
plot_metric(
    "train_loss",
    "Training Loss",
    "Training Loss Across Augmentation Conditions",
    "training_loss_curves.png"
)


# Figure 2: Validation loss
plot_metric(
    "val_loss",
    "Validation Loss",
    "Validation Loss Across Augmentation Conditions",
    "validation_loss_curves.png"
)


# Figure 3: Validation accuracy
plot_metric(
    "val_acc",
    "Validation Accuracy (%)",
    "Validation Accuracy Across Augmentation Conditions",
    "validation_accuracy_curves.png"
)


# Figure 4: Training versus validation loss
fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 9),
    sharex=True,
    sharey=True
)

for ax, condition, label in zip(
    axes.flat,
    CONDITIONS,
    LABELS
):

    train_mean, train_std = aggregated[
        (condition, "train_loss")
    ]

    val_mean, val_std = aggregated[
        (condition, "val_loss")
    ]

    ax.plot(
        EPOCHS,
        train_mean,
        label="Training Loss"
    )

    ax.plot(
        EPOCHS,
        val_mean,
        label="Validation Loss"
    )

    ax.fill_between(
        EPOCHS,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.12
    )

    ax.fill_between(
        EPOCHS,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.12
    )

    ax.set_title(label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")

    ax.legend()
    ax.grid(alpha=0.3)

# Hide unused subplot
axes.flat[-1].axis("off")

fig.suptitle(
    "Training vs. Validation Loss",
    fontsize=16
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "training_validation_loss_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Calculate convergence statistics
summary = []

for condition in CONDITIONS:

    train_mean, _ = aggregated[
        (condition, "train_loss")
    ]

    val_mean, _ = aggregated[
        (condition, "val_loss")
    ]

    acc_mean, acc_std = aggregated[
        (condition, "val_acc")
    ]

    best_accuracy_index = np.argmax(acc_mean)
    best_loss_index = np.argmin(val_mean)

    # First epoch reaching 85% mean validation accuracy
    reached = np.where(acc_mean >= 85)[0]

    epoch_85 = (
        int(EPOCHS[reached[0]])
        if len(reached) > 0
        else None
    )

    summary.append({
        "condition": condition,
        "final_train_loss": train_mean[-1],
        "final_val_loss": val_mean[-1],
        "final_val_accuracy": acc_mean[-1],
        "final_val_accuracy_std": acc_std[-1],
        "best_mean_val_accuracy": acc_mean[
            best_accuracy_index
        ],
        "best_accuracy_epoch": int(
            EPOCHS[best_accuracy_index]
        ),
        "minimum_mean_val_loss": val_mean[
            best_loss_index
        ],
        "minimum_val_loss_epoch": int(
            EPOCHS[best_loss_index]
        ),
        "epoch_reaching_85_percent": epoch_85,
        "final_loss_gap": (
            val_mean[-1] - train_mean[-1]
        )
    })


# Save convergence summary
with open(
    TABLES_DIR / "training_convergence_summary.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)


# Figure 5: Final validation accuracy
fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.bar(
    LABELS,
    [
        row["final_val_accuracy"]
        for row in summary
    ],
    yerr=[
        row["final_val_accuracy_std"]
        for row in summary
    ],
    capsize=5
)

ax.bar_label(
    bars,
    fmt="%.2f",
    padding=5
)

ax.set_ylabel("Validation Accuracy (%)")
ax.set_ylim(0, 100)

ax.set_title(
    "Final Validation Accuracy at Epoch 40"
)

ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "final_validation_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Display final results
print("\nTraining Performance Analysis")
print("=" * 110)

print(f"Training histories loaded: {len(histories)}")
print(f"Epochs per training run: {len(EPOCHS)}")
print(
    f"Total epoch records: "
    f"{len(histories) * len(EPOCHS)}"
)

print("-" * 110)

print(
    f"{'Model':<25}"
    f"{'Final Val (%)':>15}"
    f"{'Best Val (%)':>15}"
    f"{'Best Epoch':>12}"
    f"{'Epoch 85%':>12}"
    f"{'Loss Gap':>12}"
)

for label, row in zip(LABELS, summary):

    epoch_85 = row["epoch_reaching_85_percent"]

    epoch_text = (
        str(epoch_85)
        if epoch_85 is not None
        else "Not reached"
    )

    print(
        f"{label:<25}"
        f"{row['final_val_accuracy']:>15.2f}"
        f"{row['best_mean_val_accuracy']:>15.2f}"
        f"{row['best_accuracy_epoch']:>12}"
        f"{epoch_text:>12}"
        f"{row['final_loss_gap']:>12.4f}"
    )

print("=" * 110)

print("\nFigures saved to:", FIGURES_DIR)
print("Tables saved to:", TABLES_DIR)

print("\nTraining performance analysis completed.")
