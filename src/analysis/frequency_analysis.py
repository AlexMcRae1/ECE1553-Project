"""Frequency analysis: why each augmentation helps on some corruptions and
hurts on others (after Yin et al. 2019, "A Fourier perspective on model
robustness").

Three parts, each saving a figure and a CSV into --out:

A. What each CIFAR-10-C corruption changes (no models needed).
   For every corruption (default: severity 3), the difference between the
   corrupted and clean image is moved into the 2D Fourier domain, and its
   energy is split into low / mid / high spatial-frequency bands (thirds of
   the Nyquist radius). Noise-like corruptions should put most energy at
   high frequency, fog and contrast at low frequency.
     -> corruption_frequency_bands.csv, fig_corruption_frequency.png

B. Which frequencies each model is sensitive to (Fourier heat map).
   Each test image gets one Fourier basis pattern U(i,j) added, with L2 norm
   --eps in [0,1] pixel space and a random sign per colour channel; the
   model's error rate is recorded for every frequency (i,j) in -15..15.
   Centre of each map = low frequency, edges = high frequency.
     -> fourier_heatmap_error.csv, fourier_band_error.csv,
        fig_fourier_heatmaps.png

C. Does a corruption's frequency content predict each model's gain?
   Gain per corruption (from cifar10c_accuracy.csv, mean over seeds and
   severities, minus the baseline) against the corruption's high-frequency
   share from part A, with the Spearman correlation per model.
     -> gain_vs_frequency.csv, fig_gain_vs_frequency.png

Run from the project root on the GPU machine (part A also runs on a CPU):
  python src/analysis/frequency_analysis.py \
      --run-dir phase2_results/20261214_011948
  # add the fine-tuned models to the heat maps:
  python src/analysis/frequency_analysis.py \
      --run-dir phase2_results/20261214_011948 \
      --extra-run-dir /finetune_results/<timestamp>
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from torchvision import datasets  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from models import model_from_checkpoint  # noqa: E402

CONDITIONS = ["baseline", "noise", "blur", "brightness", "compression"]
LABELS = {"baseline": "Baseline", "noise": "Gaussian noise",
          "blur": "Gaussian blur", "brightness": "Bright./contrast",
          "compression": "JPEG"}
FAMILY = {  # CIFAR-10-C's own grouping, plus its 4 extra corruptions
    "gaussian_noise": "Noise", "shot_noise": "Noise",
    "impulse_noise": "Noise", "speckle_noise": "Noise",
    "defocus_blur": "Blur", "glass_blur": "Blur", "motion_blur": "Blur",
    "zoom_blur": "Blur", "gaussian_blur": "Blur",
    "snow": "Weather", "frost": "Weather", "fog": "Weather",
    "brightness": "Weather", "spatter": "Weather",
    "contrast": "Digital", "elastic_transform": "Digital",
    "pixelate": "Digital", "jpeg_compression": "Digital",
    "saturate": "Digital"}
FAMILY_COLOR = {"Noise": "#D55E00", "Blur": "#0072B2",
                "Weather": "#009E73", "Digital": "#7F7F7F"}
# The 5 corruptions that one of our training augmentations directly covers
SEEN = {"gaussian_noise", "gaussian_blur", "brightness", "contrast",
        "jpeg_compression"}
N = 32                     # image size
NYQUIST = N // 2           # 16
BANDS = {"low": (0, NYQUIST / 3), "mid": (NYQUIST / 3, 2 * NYQUIST / 3),
         "high": (2 * NYQUIST / 3, np.inf)}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def radius_grid():
    f = np.fft.fftfreq(N) * N          # 0, 1, ..., 15, -16, ..., -1
    u, v = np.meshgrid(f, f, indexing="ij")
    return np.sqrt(u ** 2 + v ** 2)


# ---------------------------------------------------------------- part A
def corruption_spectra(clean, c10c_dir, severity):
    """clean: (n, 32, 32, 3) uint8. Returns {corruption: {band: share}}."""
    n = len(clean)
    r = radius_grid()
    clean_f = clean.astype(np.float32) / 255
    out = {}
    for f in sorted(c10c_dir.glob("*.npy")):
        if f.name == "labels.npy":
            continue
        imgs = np.load(f, mmap_mode="r")
        block = imgs[(severity - 1) * n: severity * n].astype(np.float32) / 255
        diff = block - clean_f                                # (n, 32, 32, 3)
        power = np.abs(np.fft.fft2(diff, axes=(1, 2))) ** 2   # per channel
        power = power.mean(axis=(0, 3))                       # (32, 32)
        total = max(power.sum(), 1e-12)
        out[f.stem] = {b: float(power[(r >= lo) & (r < hi)].sum() / total)
                       for b, (lo, hi) in BANDS.items()}
        out[f.stem]["rms_change"] = float(np.sqrt((diff ** 2).mean()))
        print(f"  A: {f.stem:18s} high-frequency share "
              f"{out[f.stem]['high']:.2f}", flush=True)
    return out


def plot_corruption_spectra(spec, path):
    names = sorted(spec, key=lambda k: spec[k]["high"])
    fig, ax = plt.subplots(figsize=(3.5, 4.2))
    y = np.arange(len(names))
    left = np.zeros(len(names))
    shades = {"low": 0.25, "mid": 0.55, "high": 1.0}
    for band in ["low", "mid", "high"]:
        vals = np.array([spec[k][band] for k in names])
        colors = [FAMILY_COLOR[FAMILY.get(k, "Digital")] for k in names]
        ax.barh(y, vals, left=left, color=colors, alpha=shades[band],
                edgecolor="white", linewidth=0.4)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels([k.replace("_", " ") for k in names])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of the change's energy (dark = high frequency)")
    ax.set_title("Fig A", loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
               FAMILY_COLOR.values()]
    ax.legend(handles, FAMILY_COLOR.keys(), frameon=False,
              loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=4,
              handlelength=1, columnspacing=0.8)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- part B
def fourier_basis(i, j):
    """Real, unit-L2 32x32 image of spatial frequency (i, j)."""
    spec = np.zeros((N, N), dtype=np.complex64)
    spec[i % N, j % N] = 1
    spec[-i % N, -j % N] = 1
    basis = np.real(np.fft.ifft2(spec))
    return basis / np.linalg.norm(basis)


@torch.inference_mode()
def fourier_heatmap(model, images, labels, eps, device, batch):
    """images: (n, 3, 32, 32) float in [0, 1] on device -> (31, 31) error %."""
    k = NYQUIST - 1                                    # 15
    heat = np.full((2 * k + 1, 2 * k + 1), np.nan)
    gen = torch.Generator(device="cpu").manual_seed(0)
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            if not np.isnan(heat[i + k, j + k]):
                continue                       # filled by symmetry already
            basis = torch.from_numpy(fourier_basis(i, j)).float().to(device)
            wrong = 0
            for s in range(0, len(images), batch):
                x = images[s:s + batch]
                sign = (torch.randint(0, 2, (len(x), 3, 1, 1), generator=gen)
                        .float() * 2 - 1).to(device)
                x = (x + eps * sign * basis).clamp(0, 1)
                x = ((x - 0.5) / 0.5).contiguous(
                    memory_format=torch.channels_last)
                with torch.autocast(device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    pred = model(x).argmax(1)
                wrong += (pred != labels[s:s + batch]).sum().item()
            err = 100 * wrong / len(images)
            heat[i + k, j + k] = err
            heat[-i + k, -j + k] = err         # U(i,j) == U(-i,-j)
    return heat


def band_errors(heat):
    k = NYQUIST - 1
    idx = np.arange(-k, k + 1)
    r = np.sqrt(idx[:, None] ** 2 + idx[None, :] ** 2)
    return {b: float(np.nanmean(heat[(r >= lo) & (r < hi)]))
            for b, (lo, hi) in BANDS.items()}


def plot_heatmaps(heats, path):
    names = list(heats)
    cols = min(5, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 1.75 * rows + 0.5),
                             squeeze=False, sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.2, "hspace": 0.45})
    vmax = max(np.nanmax(h) for h in heats.values())
    k = NYQUIST - 1
    for ax, name in zip(axes.flat, names):
        im = ax.imshow(heats[name], cmap="viridis", vmin=0, vmax=vmax,
                       extent=[-k - .5, k + .5, k + .5, -k - .5])
        ax.set_title(name.replace(" (pretrained)", "\n(pretrained)"),
                     loc="left", fontsize=8)
        ax.set_xticks([-10, 0, 10])
        ax.set_yticks([-10, 0, 10])
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("Error rate (%)")
    fig.supxlabel("Horizontal frequency (centre = low)", fontsize=9)
    fig.supylabel("Vertical frequency", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- part C
def gains_per_corruption(acc_csv):
    """Mean accuracy over seeds and severities, phase2 rows only."""
    acc = {}
    with open(acc_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row["phase"] not in ("phase2", "finetune"):
                continue
            key = (row["condition"], row["corruption"])
            acc.setdefault(key, []).append(float(row["accuracy"]))
    mean = {k: float(np.mean(v)) for k, v in acc.items()}
    corruptions = sorted({c for _, c in mean})
    return {cond: {c: mean[(cond, c)] - mean[("baseline", c)]
                   for c in corruptions if (cond, c) in mean}
            for cond in CONDITIONS[1:]
            if any((cond, c) in mean for c in corruptions)}


def plot_gain_vs_frequency(gains, spec, path):
    conds = list(gains)
    fig, axes = plt.subplots(1, len(conds), figsize=(7.2, 2.2),
                             sharey=True, squeeze=False)
    rows = []
    for ax, cond in zip(axes[0], conds):
        cs = [c for c in gains[cond] if c in spec]
        x = np.array([spec[c]["high"] for c in cs])
        y = np.array([gains[cond][c] for c in cs])
        rho, pval = spearmanr(x, y)
        ax.axhline(0, color="#999999", linewidth=0.6)
        for c, xi, yi in zip(cs, x, y):
            color = FAMILY_COLOR[FAMILY.get(c, "Digital")]
            ax.scatter(xi, yi, s=14, color=color,
                       marker="o" if c not in SEEN else "s",
                       edgecolor="white", linewidth=0.3, zorder=3)
            rows.append({"condition": cond, "corruption": c,
                         "high_freq_share": round(xi, 4),
                         "gain_points": round(yi, 3), "seen": c in SEEN})
        mid = (x.min() + x.max()) / 2
        for c in dict.fromkeys((cs[int(np.argmax(y))], cs[int(np.argmin(y))])):
            xc = spec[c]["high"]
            ax.annotate(c.replace("_", " "), (xc, gains[cond][c]),
                        fontsize=6, textcoords="offset points",
                        xytext=(4 if xc <= mid else -4, 2),
                        ha="left" if xc <= mid else "right")
        ax.set_title(f"{LABELS[cond]}\nSpearman ρ = {rho:.2f}", loc="left")
        ax.margins(0.1)
        ax.set_xlabel("High-frequency share")
    axes[0][0].set_ylabel("Gain over baseline (points)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=4)
               for c in FAMILY_COLOR.values()]
    handles.append(plt.Line2D([], [], marker="s", ls="", color="black",
                              markersize=4))
    fig.legend(handles, [*FAMILY_COLOR.keys(), "covered by training"],
               frameon=False, ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, 1.04))
    fig.savefig(path)
    plt.close(fig)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True,
                   help="phase2_results/<timestamp> (models + "
                        "cifar10c_accuracy.csv)")
    p.add_argument("--extra-run-dir", default=None,
                   help="e.g. finetune_results/<timestamp>: its seed-0 "
                        "models are added to the heat maps")
    p.add_argument("--c10c-dir", default="/CIFAR-10-C")
    p.add_argument("--cifar-root", default="/workspace/datasets/cifar10")
    p.add_argument("--out", default="analysis_results/frequency")
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--eps", type=float, default=4.0)
    p.add_argument("--n-images", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0,
                   help="which seed's model to use for the heat maps")
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--skip-heatmaps", action="store_true")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.run_dir)

    test = datasets.CIFAR10(root=args.cifar_root, train=False, download=True)
    clean = np.asarray(test.data)                     # (10000, 32, 32, 3)
    labels = np.asarray(test.targets)

    # A
    print("Part A: frequency content of each corruption")
    spec = corruption_spectra(clean, Path(args.c10c_dir), args.severity)
    write_csv(out / "corruption_frequency_bands.csv",
              [{"corruption": k, "family": FAMILY.get(k, ""),
                **{b: round(v, 4) for b, v in d.items()}}
               for k, d in sorted(spec.items(), key=lambda kv: kv[1]["high"])])
    plot_corruption_spectra(spec, out / "fig_corruption_frequency.png")

    # B
    if not args.skip_heatmaps:
        print("Part B: Fourier heat maps")
        rng = np.random.default_rng(0)
        idx = rng.choice(len(clean), size=min(args.n_images, len(clean)),
                         replace=False)
        imgs = torch.from_numpy(clean[idx]).permute(0, 3, 1, 2).float() / 255
        imgs, labs = imgs.to(device), torch.from_numpy(labels[idx]).to(device)
        models = [(LABELS[c], run_dir / f"{c}_seed{args.seed}.pt")
                  for c in CONDITIONS]
        if args.extra_run_dir:
            models += [(f"{LABELS[c]} (pretrained)",
                        Path(args.extra_run_dir) / f"{c}_seed{args.seed}.pt")
                       for c in CONDITIONS]
        heats, band_rows, heat_rows = {}, [], []
        for name, path in models:
            if not path.exists():
                print(f"  B: {path} not found, skipped")
                continue
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            model = model_from_checkpoint(ckpt).to(
                device, memory_format=torch.channels_last).eval()
            heats[name] = fourier_heatmap(model, imgs, labs, args.eps,
                                          device, args.batch)
            bands = band_errors(heats[name])
            band_rows.append({"model": name,
                              **{f"{b}_freq_error": round(v, 2)
                                 for b, v in bands.items()}})
            k = NYQUIST - 1
            for i in range(-k, k + 1):
                for j in range(-k, k + 1):
                    heat_rows.append({"model": name, "i": i, "j": j,
                                      "error": round(heats[name][i + k, j + k], 2)})
            print(f"  B: {name:32s} error low/mid/high "
                  f"{bands['low']:.1f} / {bands['mid']:.1f} / "
                  f"{bands['high']:.1f}", flush=True)
            del model
        if heats:
            write_csv(out / "fourier_band_error.csv", band_rows)
            write_csv(out / "fourier_heatmap_error.csv", heat_rows)
            plot_heatmaps(heats, out / "fig_fourier_heatmaps.png")

    # C
    acc_csv = run_dir / "cifar10c_accuracy.csv"
    if acc_csv.exists():
        print("Part C: gain against high-frequency share")
        gains = gains_per_corruption(acc_csv)
        rows = plot_gain_vs_frequency(gains, spec,
                                      out / "fig_gain_vs_frequency.png")
        write_csv(out / "gain_vs_frequency.csv", rows)
        for cond in gains:
            cs = [c for c in gains[cond] if c in spec]
            rho, _ = spearmanr([spec[c]["high"] for c in cs],
                               [gains[cond][c] for c in cs])
            print(f"  C: {LABELS[cond]:22s} Spearman rho = {rho:.2f}")
    else:
        print(f"Part C skipped: {acc_csv} not found")
    print("Saved to", out)


if __name__ == "__main__":
    main()
