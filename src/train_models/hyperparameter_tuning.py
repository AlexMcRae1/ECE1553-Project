# Hyperparameter tuning of ResNet-18 models from scratch

if __package__:
    from .. import models, setup_data, train, augmentations
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import models
    import setup_data
    import train
    import augmentations

import torch
import torch.nn as nn
import random
import numpy as np
import csv
import argparse

from pathlib import Path
from itertools import product
from datetime import datetime
from torchvision import transforms


def main():
    # ---------------------------------------------------------
    # Execution arguments
    # ---------------------------------------------------------

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--mode',
        choices=['smoke', 'benchmark', 'full'],
        default='smoke'
    )

    parser.add_argument('--num-workers', type=int, default=12)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error('--num-workers must be non-negative')


    # ---------------------------------------------------------
    # Device and output directory
    # ---------------------------------------------------------

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    if device.type != 'cuda':
        raise RuntimeError("CUDA GPU is not available.")

    # Optimize for the RTX 5070 Ti and the 13.44-CPU container quota.
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    num_workers = args.num_workers

    print(f"Using device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
    print(f"DataLoader workers: {num_workers}")

    project_root = Path(__file__).resolve().parents[2]

    results_dir = (
        project_root / 'tuning_results'
        / datetime.now().strftime('%Y%m%d_%H%M%S')
    )

    results_dir.mkdir(parents=True)


    # ---------------------------------------------------------
    # Define data transformations
    # ---------------------------------------------------------

    normalize = transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])

    noise_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomApply(
            [augmentations.GaussianNoise(std=0.1)],
            p=0.5
        ),
        normalize
    ])

    blur_transform = transforms.Compose([
        transforms.RandomApply(
            [augmentations.GaussianBlur()],
            p=0.5
        ),
        transforms.ToTensor(),
        normalize
    ])

    brightness_transform = transforms.Compose([
        transforms.RandomApply(
            [augmentations.BrightnessContrast()],
            p=0.5
        ),
        transforms.ToTensor(),
        normalize
    ])

    compression_transform = transforms.Compose([
        transforms.RandomApply(
            [augmentations.JPEGCompression()],
            p=0.5
        ),
        transforms.ToTensor(),
        normalize
    ])

    augmentation_types = {
        'baseline': eval_transform,
        'noise': noise_transform,
        'blur': blur_transform,
        'brightness': brightness_transform,
        'compression': compression_transform
    }


    # ---------------------------------------------------------
    # Define hyperparameter grid
    # ---------------------------------------------------------

    learning_rates = [1e-4, 1e-3]
    scheduler_types = [None, 'step', 'cosine']
    batch_sizes = [64, 128]
    dropout_rates = [0.0, 0.3]

    max_epochs = 40
    patience = 5
    seed = 0


    # ---------------------------------------------------------
    # Configure execution mode
    # ---------------------------------------------------------

    if args.mode == 'smoke':

        augmentation_types = {
            'baseline': eval_transform
        }

        learning_rates = [1e-3]
        scheduler_types = ['cosine']
        batch_sizes = [128]
        dropout_rates = [0.3]

        max_epochs = 2


    elif args.mode == 'benchmark':

        learning_rates = [1e-3]
        scheduler_types = ['cosine']
        batch_sizes = [128]
        dropout_rates = [0.3]

        max_epochs = 40


    grid = list(product(
        learning_rates,
        scheduler_types,
        batch_sizes,
        dropout_rates
    ))

    total_trials = len(augmentation_types) * len(grid)

    loss_fn = nn.CrossEntropyLoss()

    print(f"Execution mode: {args.mode}")
    print(f"Trials per augmentation: {len(grid)}")
    print(f"Total trials: {total_trials}")
    print(f"Maximum epochs: {max_epochs}")
    print(f"Results directory: {results_dir}")


    # ---------------------------------------------------------
    # Calculate classification accuracy
    # ---------------------------------------------------------

    @torch.no_grad()
    def evaluate_accuracy(model, loader, device):

        model.eval()

        correct = torch.zeros((), dtype=torch.long, device=device)
        total = 0

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(device, non_blocking=True,
                                 memory_format=torch.channels_last)
            y_batch = y_batch.to(device, non_blocking=True)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16,
                                enabled=torch.cuda.is_bf16_supported()):
                predictions = model(X_batch).argmax(dim=1)

            correct += (predictions == y_batch).sum()
            total += y_batch.size(0)

        return correct.item() / total


    # ---------------------------------------------------------
    # Hyperparameter grid search
    # ---------------------------------------------------------

    completed_trials = 0

    with open(
        results_dir / 'grid_search_results.csv',
        'w',
        newline=''
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            'augmentation',
            'trial',
            'learning_rate',
            'scheduler',
            'batch_size',
            'dropout',
            'best_val_loss',
            'val_accuracy',
            'best_epoch',
            'stopping_epoch',
            'training_seconds',
            'checkpoint'
        ])

        file.flush()

        # Train models for each augmentation type
        for augmentation, transform in augmentation_types.items():

            print("\n" + "=" * 60)
            print(f"Training augmentation: {augmentation}")
            print("=" * 60)

            model_dir = results_dir / augmentation
            model_dir.mkdir()

            best_val_loss = float('inf')

            # Create the same dataset split for each augmentation
            train_set, val_set, test_set = (
                setup_data.split_CIFAR_data(
                    seed=seed,
                    train_transform=transform,
                    val_transform=eval_transform,
                    test_transform=eval_transform
                )
            )

            # Try every hyperparameter combination
            for trial, (lr, scheduler, batch_size, dropout) in enumerate(
                grid, start=1
            ):

                print("\n" + "-" * 60)
                print(f"Overall trial: {completed_trials + 1}/{total_trials}")
                print(f"Augmentation: {augmentation}")
                print(f"Trial: {trial}/{len(grid)}")
                print(f"Learning rate: {lr}")
                print(f"Scheduler: {scheduler}")
                print(f"Batch size: {batch_size}")
                print(f"Dropout: {dropout}")
                print("-" * 60)

                # Reset random seeds before each trial
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)

                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

                # Create data loaders
                train_loader, val_loader, test_loader = (
                    setup_data.make_data_loaders(
                        train_set,
                        val_set,
                        test_set,
                        batch_size=batch_size,
                        num_workers=num_workers
                    )
                )

                # Create a completely new model
                # No pretrained weights or checkpoints are loaded
                model = models.create_resnet(
                    dropout=dropout
                ).to(device)

                # Train model from scratch
                train_dict = train.train_resnet(
                    model,
                    train_loader,
                    val_loader,
                    loss_fn=loss_fn,
                    device=device,
                    max_epochs=max_epochs,
                    patience=patience,
                    min_delta=1e-4,
                    lr=lr,
                    scheduler_type=scheduler
                )

                # Calculate accuracy of restored best checkpoint
                val_accuracy = evaluate_accuracy(
                    train_dict['model'],
                    val_loader,
                    device
                )

                print(
                    f"Validation accuracy: "
                    f"{val_accuracy * 100:.2f}%"
                )

                # Record hyperparameters and validation accuracy
                train_dict['hyperparameters'] = {
                    'augmentation': augmentation,
                    'learning_rate': lr,
                    'scheduler': scheduler,
                    'batch_size': batch_size,
                    'dropout': dropout,
                    'max_epochs': max_epochs,
                    'patience': patience,
                    'seed': seed,
                    'num_workers': num_workers,
                    'bf16': torch.cuda.is_bf16_supported()
                }

                train_dict['val_accuracy'] = val_accuracy

                # Save checkpoint for this trial
                trial_path = model_dir / f'trial_{trial}.pt'

                train.save_resnet_model(
                    train_dict,
                    trial_path
                )

                # Record results in CSV
                writer.writerow([
                    augmentation,
                    trial,
                    lr,
                    scheduler if scheduler is not None else 'none',
                    batch_size,
                    dropout,
                    train_dict['best_val_loss'],
                    val_accuracy,
                    train_dict['best_epoch'],
                    train_dict['stopping_epoch'],
                    train_dict['training_seconds'],
                    str(trial_path.relative_to(results_dir))
                ])

                file.flush()

                # Select best model based on validation loss
                if train_dict['best_val_loss'] < best_val_loss:

                    best_val_loss = train_dict['best_val_loss']

                    train.save_resnet_model(
                        train_dict,
                        model_dir / 'best_resnet.pt'
                    )

                    print(
                        f"New best validation loss: "
                        f"{best_val_loss:.4f}"
                    )

                completed_trials += 1

                # Release model references before next trial
                del train_dict
                del model
                del train_loader
                del val_loader
                del test_loader

            print(f"\nCompleted {augmentation} grid search.")
            print(f"Best validation loss: {best_val_loss:.4f}")


    print("\n" + "=" * 60)
    print("Hyperparameter tuning complete.")
    print(f"Completed trials: {completed_trials}/{total_trials}")
    print(f"Results saved to: {results_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
