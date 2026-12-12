"""Crack segmentation (classical baseline) and measurement."""
import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def segment(bgr, block=101, offset=25, min_area=150):
    """Dark-crack mask. Combines a global (Otsu) and a local threshold."""
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    local = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, block | 1, offset)
    mask = (gray < otsu) & ((local > 0) | (gray < otsu * 0.6))
    labels, _ = ndimage.label(mask)
    keep = np.bincount(labels.ravel()) >= min_area
    keep[0] = False
    return keep[labels]


def _length(skel):
    """Skeleton length in pixels; diagonal links count as sqrt(2)."""
    s = skel.astype(bool)
    h = (s[:, 1:] & s[:, :-1]).sum()
    v = (s[1:] & s[:-1]).sum()
    d1 = (s[1:, 1:] & s[:-1, :-1] & ~s[1:, :-1] & ~s[:-1, 1:]).sum()
    d2 = (s[1:, :-1] & s[:-1, 1:] & ~s[1:, 1:] & ~s[:-1, :-1]).sum()
    return float(h + v + np.sqrt(2) * (d1 + d2))


def measure(mask, mm_per_px):
    skel = skeletonize(mask)
    widths = 2 * ndimage.distance_transform_edt(mask)[skel] * mm_per_px
    neighbours = ndimage.convolve(skel.astype(int), np.ones((3, 3), int), mode="constant") - 1
    _, junctions = ndimage.label(skel & (neighbours >= 3), structure=np.ones((3, 3)))
    length = _length(skel) * mm_per_px
    area_mm2 = mask.size * mm_per_px ** 2
    return {
        "crack_area_mm2": float(mask.sum() * mm_per_px ** 2),
        "crack_area_ratio_pct": float(100 * mask.mean()),
        "crack_length_mm": length,
        "mean_width_mm": float(widths.mean()) if widths.size else 0.0,
        "max_width_mm": float(widths.max()) if widths.size else 0.0,
        "density_mm_per_mm2": length / area_mm2,
        "junctions": int(junctions),
    }


def overlay(bgr, mask):
    out = bgr.copy()
    out[mask] = (0.35 * out[mask] + 0.65 * np.array([0, 0, 255])).astype(np.uint8)
    out[skeletonize(mask)] = (0, 255, 255)
    return out


def scores(pred, truth):
    tp = (pred & truth).sum()
    fp = (pred & ~truth).sum()
    fn = (~pred & truth).sum()
    return {"dice": 2 * tp / max(2 * tp + fp + fn, 1), "iou": tp / max(tp + fp + fn, 1),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}
