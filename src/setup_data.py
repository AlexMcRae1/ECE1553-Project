
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


class TransformedDataset(Dataset):
  def __init__(self, dataset, transform):
    self.dataset = dataset
    self.transform = transform

  def __getitem__(self, index):
    image, target = self.dataset[index]
    if self.transform is not None:
      image = self.transform(image)
    return image, target

  def __len__(self):
    return len(self.dataset)


# Splits CIFAR10 into train/validation sets and keeps the official test set.
def split_CIFAR_data(
    seed=0,
    train_transform=None,
    val_transform=None,
    test_transform=None,
    root="/workspace/datasets/cifar10",
):
  default_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
  ])
  train_transform = default_transform if train_transform is None else train_transform
  val_transform = default_transform if val_transform is None else val_transform
  test_transform = default_transform if test_transform is None else test_transform

  trainset = datasets.CIFAR10(
      root=root,
      train=True,
      download=True,
      transform=None
  )

  testset = datasets.CIFAR10(
      root=root,
      train=False,
      download=True,
      transform=None
  )

  train_indices, val_indices = train_test_split(
      range(len(trainset)),
      train_size=0.8,
      random_state=seed,
      stratify=trainset.targets
  )

  train = Subset(TransformedDataset(trainset, train_transform), train_indices)
  val = Subset(TransformedDataset(trainset, val_transform), val_indices)
  test = TransformedDataset(testset, test_transform)

  return train, val, test


# Puts the datasets into data loaders for efficient retrieval in training.

def make_data_loaders(train, val, test, batch_size, num_workers=12):

    train_loader = DataLoader(
        train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None
    )

    val_loader = DataLoader(
        val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )

    test_loader = DataLoader(
        test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )

    return train_loader, val_loader, test_loader
