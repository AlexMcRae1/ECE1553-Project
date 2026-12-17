# ECE1553-Project
Final project for ECE1553 - Analyzing Different Augmentation Types Effect on Generalization

## Environment setup

Python dependencies are listed in `requirements.txt`. The recommended setup uses
the CUDA 13.2 PyTorch wheels (`torch==2.14.1+cu132` and
`torchvision==0.29.1+cu132`); these require a compatible NVIDIA GPU and driver
to use CUDA.

Create and activate a virtual environment, then install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a CPU-only environment, install the CPU-compatible PyTorch packages
instead, along with the project's other dependency:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.14.1+cpu torchvision==0.29.1+cpu scikit-learn
```

## Training augmentation combinations

The Phase 2 runner evaluates every trained model on clean, noise, blur,
brightness/contrast, and JPEG-compressed test images. Its default run trains
the five individual conditions. To train the four two-augmentation conditions
(noise + blur, noise + brightness/contrast, JPEG + blur, and JPEG +
brightness/contrast), run:

```bash
python src/train_phase2.py --combinations
```

Combination results are saved under `combination_results/<timestamp>/`,
separate from `phase2_results/`. Each constituent augmentation is independently
applied with probability 0.5. Use `--conditions` to select specific conditions,
or `--resume <results-folder>` to continue an existing run.

To evaluate the trained checkpoints on CIFAR-10-C (19 corruption types at five
severity levels), pass the combination run folder to the evaluator:

```bash
python src/evaluate_cifar10c.py combination_results/<timestamp>
```

The evaluator reads the run's conditions and seeds from `config.json` and writes
`cifar10c_accuracy.csv` into that run folder. It also evaluates the Phase 1
models as reference results. The evaluator looks for `labels.npy` and the
corruption `.npy` files directly inside `/CIFAR-10-C/` at the filesystem root.

To generate the analysis figures and tables for the single and combined models,
first evaluate both result folders on CIFAR-10-C if their `cifar10c_accuracy.csv`
files are missing. Then pass the combination run to each analysis script:

```bash
python src/analysis/transfer_matrix.py --combination-run combination_results/<timestamp>
python src/analysis/training_curves.py --combination-run combination_results/<timestamp>
python src/analysis/unseen_corruptions.py --combination-run combination_results/<timestamp>
python src/analysis/severity_analysis.py --combination-run combination_results/<timestamp>
python src/analysis/statistical_analysis.py --combination-run combination_results/<timestamp>
```

These analyses combine the default single-augmentation run with the selected
combination run, and save their figures and tables under
`analysis_results/combination_models/`. Use `--phase2-run <folder>` to select a
different single-augmentation reference run.

To download and extract the dataset directly there, run this from the
repository:

```bash
python3 download_cifar10c.py
```

The script streams the approximately 2.9 GB archive without keeping an archive
copy and refuses to overwrite an existing dataset directory. Because it writes
under `/`, it may need to be run with elevated privileges:

```bash
python download_cifar10c.py
```
