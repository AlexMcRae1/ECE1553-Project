import csv
import random
from pathlib import Path

import torch
from torchvision import datasets, transforms
from torch.utils.data import TensorDataset, DataLoader

from models import create_resnet
from augmentations import (
    GaussianNoise,
    GaussianBlur,
    BrightnessContrast,
    JPEGCompression
)

# Configuration
ROOT = "/workspace/datasets/cifar10"

RESULTS_DIR = Path(
    "tuning_results/20261213_040130"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42
BATCH_SIZE = 128

AUGMENTATIONS = [
    "baseline",
    "noise",
    "blur",
    "brightness",
    "compression"
]

normalize = transforms.Normalize(
    (0.5, 0.5, 0.5),
    (0.5, 0.5, 0.5)
)

to_tensor = transforms.ToTensor()

# Define test transformations
test_transforms = {
    "baseline": transforms.Compose([
        to_tensor,
        normalize
    ]),

    "noise": transforms.Compose([
        to_tensor,
        GaussianNoise(std=0.1),
        normalize
    ]),

    "blur": transforms.Compose([
        GaussianBlur(),
        to_tensor,
        normalize
    ]),

    "brightness": transforms.Compose([
        BrightnessContrast(),
        to_tensor,
        normalize
    ]),

    "compression": transforms.Compose([
        JPEGCompression(),
        to_tensor,
        normalize
    ])
}


def create_test_loaders():

    raw_test = datasets.CIFAR10(
        root=ROOT,
        train=False,
        download=True,
        transform=None
    )

    loaders = {}

    for name, transform in test_transforms.items():

        random.seed(SEED)
        torch.manual_seed(SEED)

        print(f"Generating {name} test dataset...")

        images = []
        labels = []

        for image, label in raw_test:
            images.append(transform(image))
            labels.append(label)

        dataset = TensorDataset(
            torch.stack(images),
            torch.tensor(labels)
        )

        loaders[name] = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False
        )

    return loaders


def load_model(name):

    path = RESULTS_DIR / name / "best_resnet.pt"

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    dropout = checkpoint["summary"][
        "hyperparameters"
    ]["dropout"]

    model = create_resnet(dropout=dropout)

    model.load_state_dict(checkpoint["state_dict"])

    model = model.to(DEVICE)
    model.eval()

    return model


@torch.inference_mode()
def evaluate(model, loader):

    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return 100 * correct / total


def main():

    print(f"Using device: {DEVICE}")

    # Generate test datasets only once
    loaders = create_test_loaders()

    results = []

    # Evaluate every model on every test dataset
    for train_aug in AUGMENTATIONS:

        print(f"\nLoading {train_aug} model...")

        model = load_model(train_aug)

        row = {"training_augmentation": train_aug}

        for test_aug in AUGMENTATIONS:

            accuracy = evaluate(
                model,
                loaders[test_aug]
            )

            row[test_aug] = round(accuracy, 2)

            print(
                f"Train: {train_aug:12s} | "
                f"Test: {test_aug:12s} | "
                f"Accuracy: {accuracy:.2f}%"
            )

        results.append(row)

        del model

    # Save final accuracy matrix
    output_path = RESULTS_DIR / "accuracy_matrix.csv"

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "training_augmentation",
                *AUGMENTATIONS
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()