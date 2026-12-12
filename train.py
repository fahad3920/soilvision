"""Train a small U-Net.  python train.py --holdout S3
data/images/S1_day01.jpg pairs with data/masks/S1_day01.png (white = crack).
The held-out specimen is never used for training."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn

SIZE = 256


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())


class UNet(nn.Module):
    def __init__(self, c=(32, 64, 128, 256)):
        super().__init__()
        self.down = nn.ModuleList(block(i, o) for i, o in zip((3,) + c[:-1], c))
        self.up = nn.ModuleList(nn.ConvTranspose2d(o, i, 2, 2) for i, o in zip(c[:-1], c[1:]))
        self.dec = nn.ModuleList(block(2 * i, i) for i in c[:-1])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else nn.functional.max_pool2d(x, 2))
            skips.append(x)
        for i in reversed(range(len(self.up))):
            x = self.dec[i](torch.cat([skips[i], self.up[i](x)], 1))
        return self.head(x)


def tensor(bgr):
    return torch.from_numpy(bgr.transpose(2, 0, 1).astype(np.float32) / 255)


def load(path):
    m = UNet()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


@torch.no_grad()
def predict(model, bgr):
    """Tiled prediction at native resolution."""
    h, w = bgr.shape[:2]
    ph, pw = -(-h // SIZE) * SIZE, -(-w // SIZE) * SIZE
    pad = cv2.copyMakeBorder(bgr, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT)
    out = np.zeros((ph, pw), bool)
    for y in range(0, ph, SIZE):
        for x in range(0, pw, SIZE):
            logits = model(tensor(pad[y:y + SIZE, x:x + SIZE])[None])[0, 0]
            out[y:y + SIZE, x:x + SIZE] = (logits > 0).numpy()
    return out[:h, :w]


def crop(img, mask, rng, size=SIZE):
    ph, pw = max(size - img.shape[0], 0), max(size - img.shape[1], 0)
    img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    y = rng.integers(img.shape[0] - size + 1)
    x = rng.integers(img.shape[1] - size + 1)
    img, mask = img[y:y + size, x:x + size], mask[y:y + size, x:x + size]
    k = rng.integers(4)
    img, mask = np.rot90(img, k), np.rot90(mask, k)
    img = np.clip(img * rng.uniform(0.7, 1.3), 0, 255)
    return tensor(np.ascontiguousarray(img)), torch.from_numpy((mask > 127).astype(np.float32))[None]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--resume", help="weights to continue from")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--crop", type=int, default=SIZE, help="training crop size (smaller is faster)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=50, help="steps per epoch")
    a = p.parse_args()
    pairs = []
    for f in sorted(Path("data/images").iterdir()):
        img = cv2.imread(str(f))
        mask = cv2.imread(f"data/masks/{f.stem}.png", 0)
        if img is not None and mask is not None and f.stem.split("_")[0] != a.holdout:
            pairs.append((img, mask))
    if not pairs:
        raise SystemExit("No labelled training pairs found.")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = (load(a.resume).train() if a.resume else UNet()).to(dev)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    rng = np.random.default_rng(len(a.resume or ""))
    for epoch in range(a.epochs):
        total = 0
        for _ in range(a.steps):
            batch = [crop(*pairs[rng.integers(len(pairs))], rng, a.crop) for _ in range(a.batch)]
            x, y = (torch.stack(t).to(dev) for t in zip(*batch))
            logits = model(x)
            prob = logits.sigmoid()
            dice = 1 - (2 * (prob * y).sum() + 1) / (prob.sum() + y.sum() + 1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y) + dice
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {epoch + 1}: loss {total / a.steps:.4f}", flush=True)
        torch.save(model.state_dict(), "unet.pt")


if __name__ == "__main__":
    main()
