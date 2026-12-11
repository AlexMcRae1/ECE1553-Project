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
