"""Loader for the D-CRACKS dataset (Asadian, Vahedifard & Tang, 2026; CC BY 4.0 per the article).
Cite it if you use it: https://doi.org/10.6084/m9.figshare.28441910
Masks are derived crack patterns (cracks dark on white), not original photos."""
import re
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "data" / "dcracks"


def table():
    """D-CRACKS.csv plus a 'mask_path' column (empty when no image exists)."""
    d = pd.read_csv(ROOT / "D-CRACKS.csv")
    paths = {}
    for f in (ROOT / "images_binary").iterdir():
        m = re.match(r"(\d+)_binary\.(jpg|jpeg|png)$", f.name, re.I)
        if m:
            paths[int(m[1])] = str(f)
    d["mask_path"] = d["id"].map(paths)
    return d


def load_mask(path):
    """Boolean mask, True = crack. Images are JPEG so threshold rather than compare."""
    im = cv2.imread(path, 0)
    return None if im is None else im < 128
