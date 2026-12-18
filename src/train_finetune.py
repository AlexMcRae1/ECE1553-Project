"""Fine-tune an ImageNet-pretrained ResNet-18 under the five training conditions.

Professor's feedback: start from the ResNet-18 already trained on ImageNet
and fine-tune it, instead of training from scratch, and compare.

Same setup as train_phase2.py wherever possible, so the two are comparable:
  - same data split (seed 0), same five fixed test sets (seed 42)
  - same augmentations: crop + flip for all, plus the condition's own
    augmentation with p=0.5, all applied to the 32x32 images
  - Adam, batch size 128, dropout 0.3, cosine schedule, no early stopping,
    final model kept, seeds 0, 1, 2
Differences, which are standard for fine-tuning:
  - the model is torchvision's ResNet-18 with its ImageNet weights, fed
    images upsampled to 128x128 inside the model (models.PretrainedResNet)
  - lower learning rate (1e-4) and fewer epochs (15) by default
With --scratch the same upsampled architecture is trained from random
weights: a control that separates "pretrained weights" from "different
architecture/input size".

Writes only into a NEW folder finetune_results/<timestamp>/ (or under
--out-root, or the folder given with --resume).
Checkpoints have the same format as Phase 2, so evaluate_cifar10c.py works
on the folder unchanged.

Usage (from the project root, on the GPU machine):
  python src/train_finetune.py --smoke           # 1 run, 1 epoch: quick check
  python src/train_finetune.py                   # 5 conditions x 3 seeds
  python src/train_finetune.py --out-root /finetune_results  # outside /workspace
  python src/train_finetune.py --resume finetune_results/<timestamp>
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import models  # noqa: E402
import setup_data  # noqa: E402
from evaluate_models import create_test_loaders, evaluate  # noqa: E402
from train_phase2 import (ALL_CONDITIONS, CONDITIONS,  # noqa: E402
                          EVAL_TRANSFORM, TEST_COLUMNS,
                          build_train_transforms, set_seed)

PROJECT_ROOT = SRC.parent


def autocast(device):
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16)


@torch.no_grad()
def val_metrics(model, loader, loss_fn, device):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with autocast(device):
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
                            num_workers=min(2, args.num_workers),
                            pin_memory=True)

    model = models.create_pretrained_resnet(
        dropout=args.dropout, input_size=args.input_size,
        pretrained=not args.scratch).to(device, memory_format=torch.channels_last)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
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
            with autocast(device):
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
                   help="1 condition (noise), seed 0, 1 epoch")
    p.add_argument("--resume", type=str, default=None,
                   help="existing finetune_results/<timestamp> folder")
    p.add_argument("--conditions", nargs="+", default=CONDITIONS,
                   choices=ALL_CONDITIONS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--input-size", type=int, default=128,
                   help="size the 32x32 images are upsampled to in the model")
    p.add_argument("--scratch", action="store_true",
                   help="control: same architecture, random initial weights")
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--out-root", type=str,
                   default=str(PROJECT_ROOT / "finetune_results"),
                   help="where the run folder is made (checkpoints are "
                        "~45 MB each); e.g. /finetune_results when "
                        "/workspace is short of space")
    args = p.parse_args()

    if args.smoke:
        args.conditions, args.seeds, args.epochs = ["noise"], [0], 1

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    elif args.smoke:
        device = torch.device("cpu")
        print("No GPU: running the smoke test on the CPU.")
    else:
        raise RuntimeError("CUDA GPU is not available.")
    torch.set_num_threads(1)

    model_name = "resnet18_scratch_upsampled" if args.scratch else \
        "resnet18_imagenet"

    if args.resume:
        out_dir = Path(args.resume)
        if not (out_dir / "config.json").exists():
            raise SystemExit(f"{out_dir} is not a fine-tuning results folder.")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"smoke_{stamp}" if args.smoke else stamp
        if args.scratch:
            name += "_scratch"
        out_dir = Path(args.out_root) / name
        out_dir.mkdir(parents=True, exist_ok=False)
        with open(out_dir / "config.json", "w") as f:
            json.dump({**vars(args), "model": model_name,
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

    for i, (condition, seed) in enumerate(todo, 1):
        print("\n" + "=" * 60)
        print(f"Run {i}/{len(todo)}: {condition}, seed {seed} ({model_name})")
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
                "model": model_name, "input_size": args.input_size,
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
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nDone. Results in {out_dir}")


if __name__ == "__main__":
    main()
