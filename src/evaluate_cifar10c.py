"""Evaluate trained models and the Phase 1 selected models on CIFAR-10-C.

CIFAR-10-C = the CIFAR-10 test set with 19 corruptions x 5 severities.
Each <corruption>.npy holds 50,000 images: rows 0-9,999 are severity 1, ...,
rows 40,000-49,999 are severity 5. labels.npy holds the labels.

Evaluation only. Writes cifar10c_accuracy.csv into the training run folder.

The conditions and seeds are read from the training run's config.json, so the
same evaluator supports both individual and combined augmentation runs.

Run from the project root:
    python src/evaluate_cifar10c.py phase2_results/<timestamp>
    python src/evaluate_cifar10c.py combination_results/<timestamp>
    python src/evaluate_cifar10c.py /finetune_results/<timestamp>
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from models import model_from_checkpoint  # noqa: E402

C10C_DIR = Path("/") / "CIFAR-10-C"
PHASE1_DIR = SRC.parent / "tuning_results" / "20261213_040130"
PHASE1_CONDITIONS = ["baseline", "noise", "blur", "brightness", "compression"]
DEFAULT_SEEDS = [0, 1, 2]
device = torch.device("cuda")


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(ckpt)  # from scratch or ImageNet-pretrained
    return model.to(device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def accuracy_per_severity(model, images, labels):
    """images: (50000, 3, 32, 32) uint8 on the GPU -> 5 accuracies (%)."""
    preds = []
    for i in range(0, len(images), 1000):
        x = images[i:i + 1000].float() / 255
        x = ((x - 0.5) / 0.5).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds.append(model(x).argmax(dim=1))
    correct = (torch.cat(preds) == labels).view(5, -1).float().mean(dim=1)
    return [round(v * 100, 2) for v in correct.tolist()]


def model_entries(run_dir):
    config_path = run_dir / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        conditions = config["conditions"]
        seeds = config["seeds"]
        # Fine-tuned (pretrained) runs are labelled separately in the CSV
        phase = ("phase2" if config.get("model", "cifar_resnet18")
                 == "cifar_resnet18" else "finetune")
    else:
        # Preserve compatibility with older result folders lacking a config.
        conditions = PHASE1_CONDITIONS
        seeds = DEFAULT_SEEDS
        phase = "phase2"

    # (phase, condition, seed, checkpoint path)
    entries = [(phase, condition, seed,
                run_dir / f"{condition}_seed{seed}.pt")
               for seed in seeds for condition in conditions]
    entries += [("phase1", condition, 0,
                 PHASE1_DIR / condition / "best_resnet.pt")
                for condition in PHASE1_CONDITIONS]
    missing = [str(path) for _, _, _, path in entries if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing model checkpoints:\n" + "\n".join(missing))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path,
                        help="trained-model results folder")
    run_dir = parser.parse_args().run_dir

    entries = model_entries(run_dir)
    models = [load_model(e[3]) for e in entries]

    labels = torch.from_numpy(np.load(C10C_DIR / "labels.npy").astype(np.int64)).to(device)
    files = sorted(f for f in C10C_DIR.glob("*.npy") if f.name != "labels.npy")
    print(f"{len(models)} models, {len(files)} corruptions")

    with open(run_dir / "cifar10c_accuracy.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["phase", "condition", "seed", "corruption",
                         "severity", "accuracy"])
        for k, f in enumerate(files, 1):
            images = torch.from_numpy(np.load(f)).permute(0, 3, 1, 2).to(device)
            for (phase, cond, seed, _), model in zip(entries, models):
                for sev, acc in enumerate(accuracy_per_severity(model, images, labels), 1):
                    writer.writerow([phase, cond, seed, f.stem, sev, acc])
            fh.flush()
            print(f"[{k}/{len(files)}] {f.stem} done", flush=True)

    print("Saved", run_dir / "cifar10c_accuracy.csv")


if __name__ == "__main__":
    main()