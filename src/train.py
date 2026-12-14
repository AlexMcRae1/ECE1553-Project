import copy
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate_resnet(model, loader, loss_fn, device='cpu'):
    model.eval()
    device = torch.device(device)
    use_amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    total_loss = torch.zeros((), device=device)
    samples = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True,
                             memory_format=torch.channels_last)
        y_batch = y_batch.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=use_amp):
            pred = model(X_batch)
            loss = loss_fn(pred, y_batch)

        batch_size = X_batch.size(0)
        total_loss += loss.detach() * batch_size
        samples += batch_size

    return total_loss.item() / samples


def train_resnet(model, train_loader, val_loader, loss_fn, *,
                 device='cpu', max_epochs=40, patience=5,
                 min_delta=1e-4, lr=1e-3, scheduler_type=None):
    device = torch.device(device)
    use_amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()

    model = model.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 fused=(device.type == 'cuda'))

    scheduler = None
    if scheduler_type == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=10, gamma=0.1)
    elif scheduler_type == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs)
    elif scheduler_type is not None:
        raise ValueError(f"Unknown scheduler: {scheduler_type}")

    train_loss_hist = []
    val_loss_hist = []
    stale_epochs = 0
    best_epoch = 0

    # Evaluate model before training
    train_loss_hist.append(evaluate_resnet(model, train_loader, loss_fn, device))
    val_loss_hist.append(evaluate_resnet(model, val_loader, loss_fn, device))
    best_val_loss = val_loss_hist[0]
    best_state = copy.deepcopy(model.state_dict())

    print(f"BF16 mixed precision: {use_amp}")
    start_time = time.time()

    for epoch in range(1, max_epochs + 1):
        epoch_start = time.time()
        model.train()
        running_loss = torch.zeros((), device=device)
        samples = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device, non_blocking=True,
                                 memory_format=torch.channels_last)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=use_amp):
                preds = model(X_batch)
                loss = loss_fn(preds, y_batch)

            loss.backward()
            optimizer.step()

            batch_size = X_batch.size(0)
            running_loss += loss.detach() * batch_size
            samples += batch_size

        train_loss = running_loss.item() / samples
        train_loss_hist.append(train_loss)
        val_loss = evaluate_resnet(model, val_loader, loss_fn, device)
        val_loss_hist.append(val_loss)
        epoch_seconds = time.time() - epoch_start

        print(f"Epoch {epoch}/{max_epochs} - "
              f"Training Loss: {train_loss:.4f} - "
              f"Validation Loss: {val_loss:.4f} - "
              f"Time: {epoch_seconds:.2f}s")

        if scheduler is not None:
            scheduler.step()

        if (best_val_loss - val_loss) > min_delta:
            stale_epochs = 0
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        else:
            stale_epochs += 1

        if stale_epochs > patience:
            break

    training_seconds = time.time() - start_time
    model.load_state_dict(best_state)

    return {
        'model': model,
        'history': {'train': train_loss_hist, 'val': val_loss_hist},
        'best_epoch': best_epoch,
        'stopping_epoch': epoch,
        'best_val_loss': best_val_loss,
        'training_seconds': training_seconds
    }


def save_resnet_model(result, path):
    summary = {key: value for key, value in result.items() if key != 'model'}
    torch.save({'state_dict': result['model'].state_dict(),
                'summary': summary}, path)
    print('saved the selected checkpoint to', path)
