"""Measure every image in a folder.  python analyze.py data/images --width-mm 300
Crop each image to the tray first. --width-mm is the real width of the cropped image.
Name files specimen_session.jpg, e.g. S1_day03.jpg"""
import argparse
from pathlib import Path
import cv2
import pandas as pd
from soilvision.cracks import segment, measure, overlay, scores

p = argparse.ArgumentParser()
p.add_argument("folder")
p.add_argument("--width-mm", type=float, required=True)
p.add_argument("--model", help="trained U-Net weights (optional)")
p.add_argument("--truth", help="folder of hand-labelled masks (optional)")
p.add_argument("--out", default="results")
a = p.parse_args()

model = None
if a.model:
    from train import load, predict
    model = load(a.model)
out = Path(a.out)
out.mkdir(exist_ok=True)
rows = []
for f in sorted(Path(a.folder).iterdir()):
    img = cv2.imread(str(f))
    if img is None:
        continue
    mask = predict(model, img) if model else segment(img)
    row = {"image": f.name, **measure(mask, a.width_mm / img.shape[1])}
    if a.truth:
        t = cv2.imread(str(Path(a.truth) / f"{f.stem}.png"), 0)
        if t is not None:
            row.update(scores(mask, t > 127))
    rows.append(row)
    cv2.imwrite(str(out / f"{f.stem}_mask.png"), mask.astype("uint8") * 255)
    cv2.imwrite(str(out / f"{f.stem}_overlay.jpg"), overlay(img, mask))
if not rows:
    raise SystemExit("No readable images found.")
pd.DataFrame(rows).to_csv(out / "measurements.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
