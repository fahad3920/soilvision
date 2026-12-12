"""Width map, width distribution and HTML report."""
import base64
import html
import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def widths(mask, mm_per_px):
    skel = skeletonize(mask)
    dist = ndimage.distance_transform_edt(mask)
    return skel, 2 * dist * skel * mm_per_px


def width_map(bgr, mask, mm_per_px):
    """Colour each crack pixel by the width at its nearest centre line."""
    skel, w = widths(mask, mm_per_px)
    out = (bgr * 0.6).astype(np.uint8)
    if not skel.any():
        return out, 0.0
    idx = ndimage.distance_transform_edt(~skel, return_distances=False, return_indices=True)
    full = w[tuple(idx)]
    top = float(np.percentile(w[skel], 98)) or 1.0
    colour = cv2.applyColorMap(np.clip(full / top * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    out[mask] = colour[mask]
    return out, top


def report(table, images):
    """Self-contained HTML. images = {name: bgr overlay}."""
    figs = "".join(
        f"<figure><img src='data:image/jpeg;base64,{base64.b64encode(cv2.imencode('.jpg', im)[1]).decode()}'>"
        f"<figcaption>{html.escape(n)}</figcaption></figure>" for n, im in images.items())
    return ("<!doctype html><meta charset='utf-8'><title>SoilVision-AI report</title>"
            "<style>body{font-family:sans-serif;color:#17252F;margin:2rem}table{border-collapse:collapse;"
            "font-size:12px}td,th{border:1px solid #ccd;padding:4px 8px}img{max-width:100%}"
            "figure{display:inline-block;width:45%;margin:1%}</style><h1>SoilVision-AI report</h1>"
            "<p>Automated measurements. Validate against physical measurements before use.</p>"
            f"{table.round(3).to_html(index=False)}{figs}")


def crack_changes(before, after, tol=4):
    """Pixels cracked in `after` that were not cracked (even nearby) in `before`.
    Photos must be taken from the same position. Soil shifts as it shrinks, so tol is in pixels."""
    near = cv2.dilate(before.astype(np.uint8), np.ones((2 * tol + 1,) * 2, np.uint8)) > 0
    return after & ~near, before & ~(cv2.dilate(after.astype(np.uint8), np.ones((2 * tol + 1,) * 2, np.uint8)) > 0)


def change_overlay(bgr, new, lost):
    out = (bgr * 0.7).astype(np.uint8)
    out[lost] = (255, 160, 0)
    out[new] = (0, 0, 255)
    return out


def segments(mask, mm_per_px):
    """Split the crack skeleton at junctions into numbered segments with measurements."""
    import pandas as pd
    from soilvision.cracks import _length
    skel = skeletonize(mask)
    nb = ndimage.convolve(skel.astype(int), np.ones((3, 3), int), mode="constant") - 1
    junction = cv2.dilate((skel & (nb >= 3)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    lab, n = ndimage.label(skel & ~junction, structure=np.ones((3, 3)))
    dist = ndimage.distance_transform_edt(mask)
    rows = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        part = lab[sl] == i
        if part.sum() < 6:
            continue
        ys, xs = np.nonzero(part)
        pts = np.c_[xs, ys].astype(np.float32)
        vx, vy = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()[:2]
        w = 2 * dist[sl][part] * mm_per_px
        rows.append({"length_mm": _length(part) * mm_per_px, "mean_width_mm": float(w.mean()),
                     "max_width_mm": float(w.max()),
                     "angle_deg": float(np.degrees(np.arctan2(vy, vx)) % 180),
                     "x": float(xs.mean() + sl[1].start), "y": float(ys.mean() + sl[0].start)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("length_mm", ascending=False).reset_index(drop=True)
    df.insert(0, "id", df.index + 1)
    return df


def numbered(bgr, mask, segs, top=30):
    out = (bgr * 0.75).astype(np.uint8)
    out[mask] = (60, 60, 230)
    for _, r in segs.head(top).iterrows():
        p = (int(r.x), int(r.y))
        cv2.putText(out, str(int(r.id)), p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, str(int(r.id)), p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out
