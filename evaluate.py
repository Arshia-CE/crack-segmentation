import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from model import CrackSegNet
from tqdm import tqdm

def iou_score(pred, target, eps=1e-7):
    inter = (pred & target).float().sum(dim=(1,2))
    union = (pred | target).float().sum(dim=(1,2))
    return ((inter + eps) / (union + eps)).mean().item()

def dice_score(pred, target, eps=1e-7):
    inter = (pred & target).float().sum(dim=(1,2))
    denom = pred.float().sum(dim=(1,2)) + target.float().sum(dim=(1,2))
    return ((2*inter + eps) / (denom + eps)).mean().item()

def precision_score(pred, target, eps=1e-7):
    tp = (pred & target).float().sum(dim=(1,2))
    fp = (pred & (~target)).float().sum(dim=(1,2))
    return ((tp + eps) / (tp + fp + eps)).mean().item()

def recall_score(pred, target, eps=1e-7):
    tp = (pred & target).float().sum(dim=(1,2))
    fn = ((~pred) & target).float().sum(dim=(1,2))
    return ((tp + eps) / (tp + fn + eps)).mean().item()

def f1_score(pred, target, eps=1e-7):
    """F1 = 2 * (precision * recall) / (precision + recall)"""
    prec = precision_score(pred, target, eps)
    rec  = recall_score(pred, target, eps)
    return (2 * prec * rec + eps) / (prec + rec + eps)

def denormalize(img, mean = torch.tensor([0.485,0.456,0.406]).view(3,1,1), std = torch.tensor([0.229,0.224,0.225]).view(3,1,1)):
    img = img*std + mean
    img = torch.clamp(img, 0, 1).permute(1,2,0).numpy()
    return img

@torch.no_grad()
def evaluate(
    test_loader, 
    model=None, 
    weights_path="best_crackseg.pt", 
    device=None, 
    vis_samples=3, 
    threshold=0.5
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if model is None:
        model = CrackSegNet(base_ch=32)

    model = model.to(device)

    if weights_path is not None:
        ckpt = torch.load(weights_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
    model.eval()

    ious, dices, precs, recs, f1s = [], [], [], [], []
    saved = 0

    for images, masks in tqdm(test_loader, desc="Evaluating", unit="batch"):
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).squeeze(1)  # [B,H,W], bool

        batch_iou = iou_score(preds.cpu(), masks.cpu())
        batch_dice = dice_score(preds.cpu(), masks.cpu())
        batch_prec = precision_score(preds.cpu(), masks.cpu())
        batch_rec  = recall_score(preds.cpu(), masks.cpu())
        batch_f1   = f1_score(preds.cpu(), masks.cpu())

        ious.append(batch_iou)
        dices.append(batch_dice)
        precs.append(batch_prec)
        recs.append(batch_rec)
        f1s.append(batch_f1)

        if saved < vis_samples:
            for i in range(min(images.size(0), vis_samples - saved)):
                img = images[i].detach().cpu().clone()
                img = denormalize(img)

                gt = masks[i].cpu().numpy()
                pr = preds[i].cpu().numpy().astype(np.uint8)

                overlay = img.copy()
                overlay[pr==1] = [1.0, 0.0, 0.0]  # red = prediction
                overlay[gt==1] = [0.0, 1.0, 0.0]  # green = ground truth

                plt.figure(figsize=(10,3))
                plt.subplot(1,3,1); plt.imshow(img); plt.title("Image"); plt.axis("off")
                plt.subplot(1,3,2); plt.imshow(gt, cmap="gray"); plt.title("GT mask"); plt.axis("off")
                plt.subplot(1,3,3); plt.imshow(overlay); plt.title("Overlay (red=pred, green=GT)"); plt.axis("off")
                plt.tight_layout(); plt.show()

                saved += 1

    mean_iou   = float(np.mean(ious)) if ious else 0.0
    mean_dice  = float(np.mean(dices)) if dices else 0.0
    mean_prec  = float(np.mean(precs)) if precs else 0.0
    mean_rec   = float(np.mean(recs)) if recs else 0.0
    mean_f1    = float(np.mean(f1s)) if f1s else 0.0

    print(f"\n Mean IoU       on eval set: {mean_iou:.4f}")
    print(f" Mean Dice      on eval set: {mean_dice:.4f}")
    print(f" Mean Precision on eval set: {mean_prec:.4f}")
    print(f" Mean Recall    on eval set: {mean_rec:.4f}")
    print(f" Mean F1-score  on eval set: {mean_f1:.4f}")

    return {
        "IoU": mean_iou,
        "Dice": mean_dice,
        "Precision": mean_prec,
        "Recall": mean_rec,
        "F1": mean_f1
    }
