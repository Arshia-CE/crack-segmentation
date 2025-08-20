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



def denormalize(img, mean = torch.tensor([0.485,0.456,0.406]).view(3,1,1), std = torch.tensor([0.229,0.224,0.225]).view(3,1,1)):
    img = img*std + mean
    img = torch.clamp(img, 0, 1).permute(1,2,0).numpy()
    return img



@torch.no_grad()
def evaluate(test_loader, weights_path="best_crackseg.pt", device=None, vis_samples=3, threshold=0.5):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CrackSegNet(base_ch=32).to(device)

    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ious = []
    saved = 0

    for images, masks in tqdm(test_loader, desc="Evaluating", unit="batch"):
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).squeeze(1)  # [B,H,W], bool

        batch_iou = iou_score(preds.cpu(), masks.cpu())
        ious.append(batch_iou)

        if saved < vis_samples:
            for i in range(min(images.size(0), vis_samples - saved)):
                img = images[i].detach().cpu().clone()
                # denormalize ImageNet stats for display:
                img = denormalize(img)

                gt = masks[i].cpu().numpy()
                pr = preds[i].cpu().numpy().astype(np.uint8)

                overlay = img.copy()
                # red = prediction, green = ground truth
                overlay[pr==1] = [1.0, 0.0, 0.0]
                overlay[gt==1] = [0.0, 1.0, 0.0]

                plt.figure(figsize=(10,3))
                plt.subplot(1,3,1); plt.imshow(img); plt.title("Image"); plt.axis("off")
                plt.subplot(1,3,2); plt.imshow(gt, cmap="gray"); plt.title("GT mask"); plt.axis("off")
                plt.subplot(1,3,3); plt.imshow(overlay); plt.title("Overlay (red=pred, green=GT)"); plt.axis("off")
                plt.tight_layout(); plt.show()

                saved += 1

    mean_iou = float(np.mean(ious)) if ious else 0.0
    print(f"\n Mean IoU on test set: {mean_iou:.4f}")
    return mean_iou


