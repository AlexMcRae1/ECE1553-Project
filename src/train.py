import copy
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

@torch.no_grad()
def evaluate_resnet(model, loader, loss_fn, device='cpu'):
    model.eval()
    total_loss = 0
    samples = 0
    for batch in loader:
        X_batch = batch[0].to(device)
        y_batch = batch[1].to(device)

        pred = model(X_batch)

        # Compute loss summed over this batch
        batch_average_loss = loss_fn(pred, y_batch).item()

        # Need to weight by batch size to get the proper average
        samples += X_batch.size(0)
        weight_avg_loss = batch_average_loss * X_batch.size(0)
        total_loss += weight_avg_loss

    return total_loss / samples

def train_resnet(model, train_loader, val_loader, loss_fn, *, device='cpu', max_epochs=40,
             patience=5, min_delta=1e-4, lr = 1e-3):
    # TODO: Adam training, validation, checkpointing, and early stopping.
    # Return {'model', 'history', 'best_epoch', 'stopping_epoch', 'best_val_loss', 'training_seconds'}.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    train_loss_hist = []
    val_loss_hist = []
    stale_epochs = 0
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0

    # Check loss with no training
    train_loss_hist.append(evaluate_resnet(model, train_loader, loss_fn, device))
    val_loss_hist.append(evaluate_resnet(model, val_loader, loss_fn, device))

    start_time = time.time()

    for epoch in range(1, max_epochs + 1):
      model.train()
      for batch in train_loader:
        # Move inputs and labels to the active device
        X_batch = batch[0].to(device)
        y_batch = batch[1].to(device)

        optimizer.zero_grad()

        # Forward pass
        preds = model(X_batch)
        loss = loss_fn(preds, y_batch)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

      # Evaluate training/val loss after epoch
      train_loss = evaluate_resnet(model, train_loader, loss_fn, device)
      train_loss_hist.append(train_loss)

      val_loss = evaluate_resnet(model, val_loader, loss_fn, device)
      val_loss_hist.append(val_loss)

      print(f"Epoch {epoch}/{max_epochs} - Training Loss: {train_loss:.4f} - Validation Loss: {val_loss:.4f}")

      # Check if we improved
      if (best_val_loss - val_loss) > min_delta:
        stale_epochs = 0
        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch
      else:
        stale_epochs += 1

      # Stop training after not improving for several epochs
      if stale_epochs > patience:
        break

    end_time = time.time()
    training_seconds = end_time - start_time

    # Load best state checkpoint
    model.load_state_dict(best_state)

    ret_dict = {
        'model': model,
        'history': {
            'train': train_loss_hist,
            'val': val_loss_hist
        },
        'best_epoch': best_epoch,
        'stopping_epoch': epoch,
        'best_val_loss': best_val_loss,
        'training_seconds': training_seconds
    }

    return ret_dict

def save_resnet_model(result, path):
    """PROVIDED: save the restored model of `result` and its summary for later questions."""
    summary = {key: value for key, value in result.items() if key != 'model'}
    torch.save({'state_dict': result['model'].state_dict(), 'summary': summary}, path)
    print('saved the selected checkpoint to', path)
