# This file is just used to download the CIFAR-10 dataset and save it to the specified root directory.
from torchvision.datasets import CIFAR10

root = "/workspace/datasets/cifar10"

train_dataset = CIFAR10(
    root=root,
    train=True,
    download=True
)

test_dataset = CIFAR10(
    root=root,
    train=False,
    download=True
)