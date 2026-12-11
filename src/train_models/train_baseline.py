# Create and train a baseline ResNet model on CIFAR10 dataset with no data augmentation. This is a simple baseline to compare against more complex models and training strategies.

if __package__:
    from .. import models, setup_data, train
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import models
    import setup_data
    import train

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_set, val_set, test_set = setup_data.split_CIFAR_data()
train_loader, val_loader, test_loader = setup_data.make_data_loaders(train_set, val_set, test_set, batch_size=128)
loss_fn=nn.CrossEntropyLoss()

model = models.create_resnet()
model.to(device)

lr = 1e-5

train_dict = train.train_resnet(model, train_loader, val_loader, loss_fn=loss_fn, device=device, max_epochs=40, patience=5, min_delta=1e-4, lr=lr)


# Create train and validation loss plots
plt.plot(train_dict['history']['train'], label='Train Loss')
plt.plot(train_dict['history']['val'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.savefig('..\\..\\images\\baseline_train_loss_plot.png')

train.save_resnet_model(train_dict, 'baseline_resnet.pt')