# Contains logic for all the augmentations that will be used

import torch
import random
import io
from PIL import Image
from torchvision import transforms

class GaussianNoise:
    def __init__(self, std=1.0):
        self.std = std

    def __call__(self, img):
        noise = torch.randn(img.size()) * self.std
        noisy_img = img + noise
        return torch.clamp(noisy_img, 0.0, 1.0)  # Ensure pixel values are in [0, 1]

class GaussianBlur:
    def __init__(self, kernel_size=3, sigma=(0.1, 2.0)):
        self.transform = transforms.GaussianBlur(
            kernel_size=kernel_size,
            sigma=sigma
        )

    def __call__(self, img):
        return self.transform(img)

class BrightnessContrast:
    def __init__(self, brightness=0.3, contrast=0.3):
        self.transform = transforms.ColorJitter(
            brightness=brightness,
            contrast=contrast
        )

    def __call__(self, img):
        return self.transform(img)


class JPEGCompression:
    def __init__(self, quality=(30, 70)):
        self.quality = quality

    def __call__(self, img):
        quality = random.randint(*self.quality)

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)

        return Image.open(buffer).convert("RGB")