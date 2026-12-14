import torch
import torch.nn as nn
from torchvision import models

# Create a lightly modified version of ResNet 18 for use in project
def create_resnet(dropout=0.0):
  model = models.resnet18(weights=None)

  # Modify first convolution for 32x32 images
  model.conv1 = nn.Conv2d(
      3, 64,
      kernel_size=3,
      stride=1,
      padding=1,
      bias=False
  )

  # Remove the initial max pooling layer
  # We do this to avoid removing spatial dimensions immediately
  model.maxpool = nn.Identity()

  if dropout > 0:
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.fc.in_features, 10)
    )
  else:
    model.fc = nn.Linear(model.fc.in_features, 10)

  return model
