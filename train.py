import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import CrackSegNet
from loss import BCEDiceLoss


def plot_loss_functions(train_hist, val_hist):
    plt.figure(figsize=(6,4))
    plt.plot(train_hist, label="train")
    plt.plot(val_hist, label="val")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training & Validation Loss")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.show()



def train_epoch(train_loader, model, criterion, optimizer, device, epoch, epochs):
    model.train()
    running = 0.0
    loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]", leave=False)
    for images, masks in loop:
        images = images.to(device)
        masks  = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        running += loss.item() * images.size(0)
        loop.set_postfix(loss=loss.item())

    return running / len(train_loader.dataset)



def evaluate_epoch(val_loader, model, criterion, device,epoch, epochs):
    model.eval()
    running_val = 0.0
    loop = tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [Val]", leave=False)
    with torch.no_grad():
        for images, masks in loop:
            images = images.to(device)
            masks  = masks.to(device)
            logits = model(images)
            loss = criterion(logits, masks)
            running_val += loss.item() * images.size(0)
            loop.set_postfix(loss=loss.item())

    return running_val / len(val_loader.dataset)


def train(
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 40,
    model = None,
    lr: float = 1e-3,
    bce_w: float = 0.5,
    dice_w: float = 0.5,
    save_path: str = "best_crackseg.pt",
    device: str = None,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if model is None:
        model = CrackSegNet(base_ch=32).to(device)
    else:
        model = model.to(device)

    criterion = BCEDiceLoss(bce_weight=bce_w, dice_weight=dice_w)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    train_hist, val_hist = [], []
    best_val = float("inf")

    for epoch in range(1, epochs+1):
        train_loss = train_epoch(train_loader, model, criterion, optimizer, device, epoch, epochs)

        val_loss = evaluate_epoch(val_loader, model, criterion, device, epoch, epochs)
        scheduler.step(val_loss)

        train_hist.append(train_loss)
        val_hist.append(val_loss)

        print(f"Epoch {epoch}/{epochs} | train {train_loss:.4f} | val {val_loss:.4f} | lr {optimizer.param_groups[0]['lr']:.2e}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state": model.state_dict()}, save_path)

    plot_loss_functions(train_hist, val_hist)


    return save_path
