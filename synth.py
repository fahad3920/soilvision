"""Make synthetic cracked-soil images with exact masks.  python synth.py --n 400"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree


def make(rng, size=384, mask=None):
    def noise(scale):
        n = rng.standard_normal((size // scale + 1,) * 2).astype(np.float32)
        return cv2.resize(n, (size, size), interpolation=cv2.INTER_CUBIC)

    y, x = np.mgrid[:size, :size].astype(np.float32)
    # warp the grid so crack lines are irregular
    q = np.c_[(x + 7 * noise(32) + 2 * noise(8)).ravel(), (y + 7 * noise(32) + 2 * noise(8)).ravel()]
    d, _ = cKDTree(rng.uniform(-30, size + 30, (rng.integers(12, 60), 2))).query(q, k=2)
    width = np.clip(rng.uniform(2, 9) + 2 * noise(48), 0, None)
    if mask is None:
        mask = ((d[:, 1] - d[:, 0]).reshape(size, size) < width) & (noise(96) > -1.0)
    red = rng.uniform(110, 200)
    soil = red * np.array([rng.uniform(0.5, 0.8), rng.uniform(0.7, 0.9), 1.0])
    img = soil + (18 * noise(64) + 10 * noise(4) + 8 * noise(1))[..., None]
    img[rng.random((size, size)) < 0.004] *= 0.5  # dark grains are not cracks
    img[mask] *= rng.uniform(0.15, 0.5)
    img *= (1 + 0.15 * noise(192))[..., None]  # uneven light
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)
    return img, mask.astype(np.uint8) * 255


def real_patterns(rng, size=384):
    """Yield crack masks from D-CRACKS: random window of a real crack pattern."""
    from soilvision.dcracks import table, load_mask
    paths = [p for p in table().mask_path.dropna()]
    while True:
        m = load_mask(paths[rng.integers(len(paths))])
        if m is None or min(m.shape) < 100 or not 0.02 < m.mean() < 0.4:
            continue
        s = size / min(m.shape)
        m = cv2.resize(m.astype(np.uint8), None, fx=max(s, 1), fy=max(s, 1), interpolation=cv2.INTER_NEAREST)
        y, x = rng.integers(m.shape[0] - size + 1), rng.integers(m.shape[1] - size + 1)
        m = m[y:y + size, x:x + size].astype(bool)
        if 0.02 < m.mean() < 0.4:
            yield m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--from-dcracks", action="store_true",
                   help="use real D-CRACKS crack patterns with artificial soil texture")
    a = p.parse_args()
    rng = np.random.default_rng(42)
    patterns = real_patterns(rng) if a.from_dcracks else None
    prefix = "synth_dc" if patterns else "synth"
    Path("data/images").mkdir(parents=True, exist_ok=True)
    Path("data/masks").mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        img, mask = make(rng, mask=next(patterns) if patterns else None)
        cv2.imwrite(f"data/images/{prefix}_{i:04d}.jpg", img, [1, 92])
        cv2.imwrite(f"data/masks/{prefix}_{i:04d}.png", mask)
