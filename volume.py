"""Soil volume from a 3D point cloud.  python volume.py scan.ply --base-z 0
The cloud must be scaled to mm, rotated so the tray base is level (z up),
and cropped to the soil only. Gaps (cracks, side shrinkage) add no volume.
Deep cracks hidden from the camera cause error: validate against a reference."""
import argparse
import numpy as np


def volume(points, base_z=0.0, cell=1.0):
    ij = np.floor(points[:, :2] / cell).astype(int)
    _, inv = np.unique(ij, axis=0, return_inverse=True)
    order = np.argsort(inv.ravel(), kind="stable")
    groups = np.split(points[order, 2], np.cumsum(np.bincount(inv.ravel()))[:-1])
    return float(sum(max(np.median(g) - base_z, 0) for g in groups) * cell ** 2)


if __name__ == "__main__":
    import open3d as o3d
    p = argparse.ArgumentParser()
    p.add_argument("cloud")
    p.add_argument("--base-z", type=float, default=0.0)
    p.add_argument("--cell", type=float, default=1.0, help="grid size in mm")
    a = p.parse_args()
    pts = np.asarray(o3d.io.read_point_cloud(a.cloud).points)
    if not len(pts):
        raise SystemExit("Empty or unreadable point cloud.")
    print(f"Volume: {volume(pts, a.base_z, a.cell) / 1000:.2f} cm^3")
