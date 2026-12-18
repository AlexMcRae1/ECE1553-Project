"""Phase 2: controlled comparison of CIFAR-10 training augmentations.

Every condition uses the SAME training recipe (informed by the Phase 1 grid):
  - standard CIFAR augmentation for ALL conditions:
      RandomCrop(32, padding=4) + RandomHorizontalFlip
  - plus the condition's own augmentation with p=0.5 (none for baseline)
  - Adam, lr 1e-3, batch size 128, dropout 0.3, no weight decay
  - a fixed 40 epochs with a cosine LR schedule over all 40 epochs
  - NO early stopping: the FINAL model is kept. Validation (clean) is only
    monitored and logged; it is never used to pick a checkpoint.
  - seeds 0, 1, 2 (model init + augmentation randomness). The train/val
    split itself stays fixed (split seed 0), as in Phase 1.
Each finished model is scored on the same five test sets as
evaluate_models.py (seed 42, built once, identical for every model).

Single-augmentation runs write into a NEW folder phase2_results/<timestamp>/.
Combination runs write into combination_results/<timestamp>/. Both can resume
from the folder given with --resume. Never reads or changes Phase 1 checkpoints.

Usage (from the project root):
  python src/train_phase2.py --smoke        # 1 run, 2 epochs: quick check
  python src/train_phase2.py                # full: 5 conditions x 3 seeds
  python src/train_phase2.py --combinations  # 4 combinations x 3 seeds
  python src/train_phase2.py --resume phase2_results/<timestamp>
"""
import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import augmentations  # noqa: E402
import models  # noqa: E402
import setup_data  # noqa: E402
from evaluate_models import AUGMENTATIONS, create_test_loaders, evaluate  # noqa: E402

PROJECT_ROOT = SRC.parent
CONDITIONS = ["baseline", "noise", "blur", "brightness", "compression"]
COMBINATION_CONDITIONS = [
    "noise_blur", "noise_brightness",
    "compression_blur", "compression_brightness",
]
ALL_CONDITIONS = CONDITIONS + COMBINATION_CONDITIONS
# Test-set names from evaluate_models.py; "baseline" there means clean images
TEST_COLUMNS = {t: ("test_clean" if t == "baseline" else f"test_{t}")
                for t in AUGMENTATIONS}

normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
STANDARD = [transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip()]


def build_train_transforms():
    """Crop/flip for everyone, then each selected corruption with p=0.5."""
    tfs = {
        "baseline": transforms.Compose(
            [*STANDARD, transforms.ToTensor(), normalize]),
        # Noise works on tensors in [0, 1], so it goes after ToTensor
        "noise": transforms.Compose(
            [*STANDARD, transforms.ToTensor(),
             transforms.RandomApply(
                 [augmentations.GaussianNoise(std=0.1)], p=0.5),
             normalize]),
    }
    pil_augs = {"blur": augmentations.GaussianBlur(),
                "brightness": augmentations.BrightnessContrast(),
                "compression": augmentations.JPEGCompression()}
    for name, aug in pil_augs.items():
        tfs[name] = transforms.Compose(
            [*STANDARD, transforms.RandomApply([aug], p=0.5),
             transforms.ToTensor(), normalize])

    noise = augmentations.GaussianNoise(std=0.1)
    for condition, pil_name in (
            ("noise_blur", "blur"),
            ("noise_brightness", "brightness")):
        tfs[condition] = transforms.Compose(
            [*STANDARD,
             transforms.RandomApply([pil_augs[pil_name]], p=0.5),
             transforms.ToTensor(),
             transforms.RandomApply([noise], p=0.5),
             normalize])

    for condition, pil_names in (
            ("compression_blur", ("compression", "blur")),
            ("compression_brightness", ("compression", "brightness"))):
        tfs[condition] = transforms.Compose(
            [*STANDARD,
             *(transforms.RandomApply([pil_augs[name]], p=0.5)
               for name in pil_names),
             transforms.ToTensor(), normalize])
    return tfs


EVAL_TRANSFORM = transforms.Compose([transforms.ToTensor(), normalize])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def val_metrics(model, loader, loss_fn, device):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=torch.cuda.is_bf16_supported()):
            out = model(x)
            loss = loss_fn(out, y)
        loss_sum += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += y.size(0)
    return loss_sum / n, correct / n


def train_one(condition, seed, train_set, val_set, args, device):
    set_seed(seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False,
                            num_workers=2, pin_memory=True)

    model = models.create_resnet(dropout=args.dropout).to(
        device, memory_format=torch.channels_last)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True,
                     memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=torch.cuda.is_bf16_supported()):
                loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.detach() * y.size(0)
            n += y.size(0)
        lr_used = optimizer.param_groups[0]["lr"]
        scheduler.step()

        val_loss, val_acc = val_metrics(model, val_loader, loss_fn, device)
        train_loss = (running / n).item()
        history.append({"epoch": epoch, "lr": lr_used,
                        "train_loss": train_loss,
                        "val_loss": val_loss, "val_acc": val_acc})
        print(f"  [{condition} seed {seed}] epoch {epoch}/{args.epochs} "
              f"lr {lr_used:.2e} train {train_loss:.4f} "
              f"val {val_loss:.4f} acc {val_acc:.4f}", flush=True)

    return model, history, time.time() - start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true",
                   help="1 condition (noise), seed 0, 2 epochs")
    p.add_argument("--resume", type=str, default=None,
                   help="existing results folder")
    p.add_argument("--combinations", action="store_true",
                   help="train the four two-augmentation combinations")
    p.add_argument("--conditions", nargs="+", default=None,
                   choices=ALL_CONDITIONS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--num-workers", type=int, default=12)
    args = p.parse_args()

    if args.conditions is None:
        args.conditions = (COMBINATION_CONDITIONS if args.combinations
                           else CONDITIONS)
    if args.smoke:
        smoke_condition = ("noise" if "noise" in args.conditions
                           else args.conditions[0])
        args.conditions, args.seeds, args.epochs = [smoke_condition], [0], 2

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(1)

    # Output folder: always new, unless resuming our own Phase 2 folder
    if args.resume:
        out_dir = Path(args.resume)
        if not (out_dir / "config.json").exists():
            raise SystemExit(f"{out_dir} is not a training results folder.")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"smoke_{stamp}" if args.smoke else stamp
        results_root = ("combination_results"
                        if any(c in COMBINATION_CONDITIONS
                               for c in args.conditions)
                        else "phase2_results")
        out_dir = PROJECT_ROOT / results_root / name
        out_dir.mkdir(parents=True, exist_ok=False)
        with open(out_dir / "config.json", "w") as f:
            json.dump({**vars(args),
                       "standard_aug": "RandomCrop(32,pad=4)+HFlip",
                       "condition_aug_p": 0.5, "optimizer": "Adam",
                       "weight_decay": 0.0, "scheduler": "cosine",
                       "early_stopping": False,
                       "checkpoint_kept": "final epoch",
                       "split_seed": 0, "test_seed": 42}, f, indent=2)
    print(f"Results folder: {out_dir}")

    runs_csv = out_dir / "runs.csv"
    fields = ["condition", "seed", "epochs", "final_val_loss",
              "final_val_acc", "best_val_acc", "best_val_acc_epoch",
              "training_seconds", *TEST_COLUMNS.values()]
    done = set()
    if runs_csv.exists():
        with open(runs_csv, newline="") as f:
            done = {(r["condition"], int(r["seed"]))
                    for r in csv.DictReader(f)}
    else:
        with open(runs_csv, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    todo = [(c, s) for s in args.seeds for c in args.conditions
            if (c, s) not in done]
    print(f"Runs to do: {len(todo)} (already done: {len(done)})")
    if not todo:
        return

    print("Building the five fixed test sets (seed 42)...")
    test_loaders = create_test_loaders()
    train_tfs = build_train_transforms()

    # Seeds outer, so a complete set of 5 conditions finishes first
    for i, (condition, seed) in enumerate(todo, 1):
        print("\n" + "=" * 60)
        print(f"Run {i}/{len(todo)}: {condition}, seed {seed}")
        print("=" * 60)
        train_set, val_set, _ = setup_data.split_CIFAR_data(
            seed=0, train_transform=train_tfs[condition],
            val_transform=EVAL_TRANSFORM, test_transform=EVAL_TRANSFORM)

        model, history, secs = train_one(
            condition, seed, train_set, val_set, args, device)

        model.eval()
        test_acc = {TEST_COLUMNS[t]: round(evaluate(model, loader), 2)
                    for t, loader in test_loaders.items()}
        print("  test:", test_acc)

        best = max(history, key=lambda h: h["val_acc"])
        summary = {
            "hyperparameters": {
                "augmentation": condition, "seed": seed,
                "learning_rate": args.lr, "batch_size": args.batch_size,
                "dropout": args.dropout, "epochs": args.epochs,
                "scheduler": "cosine", "standard_aug": "crop+flip"},
            "history": history, "test_accuracy": test_acc,
            "training_seconds": secs}
        torch.save({"state_dict": model.state_dict(), "summary": summary},
                   out_dir / f"{condition}_seed{seed}.pt")
        with open(out_dir / f"{condition}_seed{seed}_history.json", "w") as f:
            json.dump(history, f, indent=1)

        with open(runs_csv, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow({
                "condition": condition, "seed": seed,
                "epochs": args.epochs,
                "final_val_loss": round(history[-1]["val_loss"], 5),
                "final_val_acc": round(history[-1]["val_acc"], 4),
                "best_val_acc": round(best["val_acc"], 4),
                "best_val_acc_epoch": best["epoch"],
                "training_seconds": round(secs, 1), **test_acc})

        del model
        torch.cuda.empty_cache()

    print(f"\nDone. Results in {out_dir}")


if __name__ == "__main__":
    main()