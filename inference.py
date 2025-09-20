import os
import cv2
import torch
import numpy as np
# from model import CrackSegNet

IM_SIZE = (512, 512)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

@torch.no_grad()
def run_inference(image_path,model = None, weights_path="best_crackseg.pt", device=None, threshold=0.5, visualize=True):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(image_path)
    h0, w0 = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    rgb_resized = cv2.resize(rgb, IM_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    rgb_norm = (rgb_resized - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(rgb_norm).permute(2,0,1).unsqueeze(0).to(device)  # [1,3,H,W]
    
    if model is None:
        model = CrackSegNet(base_ch=32)

    model = model.to(device)

    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    logits = model(tensor)
    prob   = torch.sigmoid(logits)[0,0].cpu().numpy()      # [H,W]
    pred_small = (prob > threshold).astype(np.uint8)       # 0/1
    pred_full = cv2.resize(pred_small, (w0, h0), interpolation=cv2.INTER_NEAREST)

    if visualize:
        overlay = rgb.astype(np.float32)/255.0
        mask3 = np.stack([pred_full, np.zeros_like(pred_full), pred_full], axis=-1).astype(np.float32)
        alpha = 0.4
        vis = (1 - alpha)*overlay + alpha*mask3
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8,4))
        plt.subplot(1,2,1); plt.imshow(rgb); plt.title("Image"); plt.axis("off")
        plt.subplot(1,2,2); plt.imshow(vis); plt.title("Prediction overlay"); plt.axis("off")
        plt.tight_layout(); plt.show()

    return pred_full

_ = run_inference("/kaggle/input/instance-segmentation-data/test/-_-_jpg.rf.122098a10c9637d04d05f0171049a8cb.jpg"
                  , weights_path=best_path, threshold=0.5, visualize=True)
