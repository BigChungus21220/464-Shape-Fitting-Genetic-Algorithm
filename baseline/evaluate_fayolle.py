"""Chamfer distance and IoU for reconstructed meshes, using the same target samples
and definitions as ../src/metrics.py.

  python evaluate_fayolle.py                       # all out/obj/Fayolle_{shape}.obj
  python evaluate_fayolle.py dog path/to/mesh.obj  # any one mesh, e.g. a GA result
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import torch
import trimesh

from mesh_utils import resample_mesh
from metrics import ShapeMetrics, chamfer_distance, winding_number

SHAPES = ["dog", "hand", "pot", "rod", "sofa"]
PADDING = 0.05  # must match preproc.padding in config.yaml
SEED = 0


def score(shape: str, pred_path: Path, device: torch.device) -> dict:
    torch.manual_seed(SEED)
    target = trimesh.load(HERE.parent / "datasets" / "shapes" / f"{shape}.obj", force="mesh")
    lo, hi = target.bounds
    pad = (hi - lo) * PADDING
    metrics = ShapeMetrics(target, (lo - pad).tolist(), (hi + pad).tolist(), device=device)

    pred = trimesh.load(pred_path, force="mesh")
    if len(pred.faces) == 0:
        return {"shape": shape, "chamfer": float("inf"), "iou": 0.0, "watertight": False}

    tris = torch.tensor(pred.triangles, device=device, dtype=torch.float32)
    surface, _ = resample_mesh(tris, torch.zeros_like(tris[:, 0]), metrics.surface_samples)
    inside = winding_number(metrics.volume_points, tris).abs() > 0.5

    inter = (inside & metrics.target_inside).sum().item()
    union = (inside | metrics.target_inside).sum().item()

    # Warn only if the boxes differ by more than 5% (clipping or a different frame)
    if abs(pred.bounds - target.bounds).max() > 0.05 * (hi - lo).max():
        print(f"Warning: {shape} bounds differ. target {target.bounds.tolist()}, pred {pred.bounds.tolist()}")

    return {
        "shape": shape,
        "chamfer": chamfer_distance(surface, metrics.target_surface),
        "iou": inter / union if union else 1.0,
        "watertight": pred.is_watertight,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = sys.argv[1:]

    if len(args) == 2:
        jobs = [(args[0], Path(args[1]))]
    elif not args:
        jobs = [(s, HERE / "out" / "obj" / f"Fayolle_{s}.obj") for s in SHAPES]
    else:
        sys.exit(__doc__)

    rows = []
    for shape, path in jobs:
        if not path.exists():
            print(f"{shape}: {path} not found, skipped")
            continue
        row = score(shape, path, device)
        rows.append(row)
        print(f"{shape}\nBest -- Chamfer: {row['chamfer']:.5g}, IoU: {row['iou']:.5g}\n")

    if rows and not args:
        out = HERE / "out" / "metrics.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
