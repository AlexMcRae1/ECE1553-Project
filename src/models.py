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


# ImageNet statistics used by the pretrained torchvision weights
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PretrainedResNet(nn.Module):
  """ImageNet-pretrained ResNet-18, fine-tuned on 32x32 CIFAR-10 images.

  It takes images normalised the project's way ((x - 0.5) / 0.5), so the data
  pipeline, our five test sets and the CIFAR-10-C evaluation are unchanged.
  Inside, it re-normalises with ImageNet statistics and upsamples to
  input_size, then runs the standard torchvision ResNet-18 with all its
  pretrained weights (original 7x7 stem and max-pool kept). At 128 px the
  feature maps entering layer1 are 32x32, as in our CIFAR ResNet-18, so the
  cost per image is about the same. Corruptions are still applied at 32x32,
  before the upsampling.
  """

  def __init__(self, dropout=0.0, input_size=128, pretrained=True):
    super().__init__()
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    self.net = models.resnet18(weights=weights)
    in_features = self.net.fc.in_features
    if dropout > 0:
      self.net.fc = nn.Sequential(nn.Dropout(p=dropout),
                                  nn.Linear(in_features, 10))
    else:
      self.net.fc = nn.Linear(in_features, 10)
    self.input_size = input_size
    self.register_buffer(
        "mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
    self.register_buffer(
        "std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

  def forward(self, x):
    x = x * 0.5 + 0.5                       # back to [0, 1]
    x = (x - self.mean) / self.std          # ImageNet normalisation
    if x.shape[-1] != self.input_size:
      x = nn.functional.interpolate(x, size=self.input_size,
                                    mode="bilinear", align_corners=False)
    return self.net(x)


def create_pretrained_resnet(dropout=0.0, input_size=128, pretrained=True):
  return PretrainedResNet(dropout=dropout, input_size=input_size,
                          pretrained=pretrained)


def model_from_checkpoint(ckpt):
  """Rebuild the right model (from scratch or pretrained) from a checkpoint
  saved by train_phase2.py or train_finetune.py, and load its weights."""
  hp = ckpt["summary"]["hyperparameters"]
  if "model" in hp and hp["model"] != "cifar_resnet18":
    model = create_pretrained_resnet(dropout=hp["dropout"],
                                     input_size=hp.get("input_size", 128),
                                     pretrained=False)
  else:
    model = create_resnet(dropout=hp["dropout"])
  model.load_state_dict(ckpt["state_dict"])
  return model
