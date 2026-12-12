import cv2
import numpy as np
from soilvision.cracks import segment, measure
from volume import volume


def test_known_crack():
    img = np.full((400, 400, 3), 170, np.uint8)
    cv2.rectangle(img, (50, 195), (349, 204), (20, 20, 20), -1)  # 300 x 10 px
    m = measure(segment(img), mm_per_px=1.0)
    assert abs(m["crack_length_mm"] - 300) < 20
    assert abs(m["mean_width_mm"] - 10) < 1.5


def test_known_volume():
    x, y = np.meshgrid(np.arange(0, 100, 0.5), np.arange(0, 50, 0.5))
    pts = np.c_[x.ravel(), y.ravel(), np.full(x.size, 20.0)]
    assert abs(volume(pts) - 100 * 50 * 20) < 1
