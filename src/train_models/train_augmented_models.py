# Create and train a baseline ResNet model on CIFAR10 dataset with no data augmentation. This is a simple baseline to compare against more complex models and training strategies.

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
import matplotlib.pyplot as plt
from torchvision import transforms

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#-----------------------------------------------------------------------------

# Create transforms for data augmentation

normalize = transforms.Normalize(
    (0.5, 0.5, 0.5),
    (0.5, 0.5, 0.5)
)

noise_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomApply([augmentations.GaussianNoise(std=0.1)], p=0.5),
    normalize
])

blur_transform = transforms.Compose([
    transforms.RandomApply([augmentations.GaussianBlur()], p=0.5),
    transforms.ToTensor(),
    normalize
])

brightness_transform = transforms.Compose([
    transforms.RandomApply([augmentations.BrightnessContrast()], p=0.5),
    transforms.ToTensor(),
    normalize
])

compression_transform = transforms.Compose([
    transforms.RandomApply([augmentations.JPEGCompression()], p=0.5),
    transforms.ToTensor(),
    normalize
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    normalize
])

loss_fn=nn.CrossEntropyLoss()
lr = 1e-5

# -----------------------------------------------------------------------------
# Train models with different augmentations

augmentation_types = ['noise', 'blur', 'brightness', 'compression']
transforms = [noise_transform, blur_transform, brightness_transform, compression_transform]

for augmentation, transform in zip(augmentation_types, transforms):

    print(f"Training with {augmentation} augmentation...")

    # Load data with specific transform for augmentation
    train_set, val_set, test_set = setup_data.split_CIFAR_data(
        train_transform=transform,
        val_transform=eval_transform,
        test_transform=eval_transform
    )
    train_loader, val_loader, test_loader = setup_data.make_data_loaders(train_set, val_set, test_set, batch_size=128)

    # Create and train the model
    model = models.create_resnet()
    model.to(device)

    train_dict = train.train_resnet(model, train_loader, val_loader, loss_fn=loss_fn, device=device, max_epochs=40, patience=5, min_delta=1e-4, lr=lr)

    # Create train and validation loss plots
    plt.plot(train_dict['history']['train'], label='Train Loss')
    plt.plot(train_dict['history']['val'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.savefig(f'{augmentation}_train_loss_plot.png')
    plt.show()

    train.save_resnet_model(train_dict, f'{augmentation}_resnet.pt')