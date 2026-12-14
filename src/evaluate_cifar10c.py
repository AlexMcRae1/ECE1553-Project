"""Evaluate the Phase 2 models and the 5 Phase 1 selected models on CIFAR-10-C.

CIFAR-10-C = the CIFAR-10 test set with 19 corruptions x 5 severities.
Each <corruption>.npy holds 50,000 images: rows 0-9,999 are severity 1, ...,
rows 40,000-49,999 are severity 5. labels.npy holds the labels.

Evaluation only. Writes cifar10c_accuracy.csv into the Phase 2 folder.

Run from the project root:
    python src/evaluate_cifar10c.py phase2_results/<timestamp>
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from models import create_resnet  # noqa: E402

C10C_DIR = Path("/workspace/datasets/CIFAR-10-C")
PHASE1_DIR = SRC.parent / "tuning_results" / "20261213_040130"
CONDITIONS = ["baseline", "noise", "blur", "brightness", "compression"]
device = torch.device("cuda")


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = create_resnet(dropout=ckpt["summary"]["hyperparameters"]["dropout"])
    model.load_state_dict(ckpt["state_dict"])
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


def main():
    run_dir = Path(sys.argv[1])

    # (phase, condition, seed, checkpoint path)
    entries = [("phase2", c, s, run_dir / f"{c}_seed{s}.pt")
               for s in [0, 1, 2] for c in CONDITIONS]
    entries += [("phase1", c, 0, PHASE1_DIR / c / "best_resnet.pt")
                for c in CONDITIONS]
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