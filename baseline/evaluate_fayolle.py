"""Chamfer distance and IoU for Fayolle & Pasko reconstructions, using the same target
samples and definitions as ../src/metrics.py.

Default (SDF mode): wraps the CSG tree as an SDF and calls ShapeMetrics exactly as the GA
does (IoU from sdf < 0, Chamfer from a resolution-64 reconstruction of the SDF).
  python evaluate_fayolle.py                  # all shapes: dog hand pot rod sofa
  python evaluate_fayolle.py pot              # one shape
  python evaluate_fayolle.py pot pot_r1       # shape pot, run name pot_r1

Mesh mode (--mesh): scores an existing mesh directly (winding-number IoU, mesh surface
samples). Use it for meshes that have no CSG files, e.g. a GA result or a cross-check.
  python evaluate_fayolle.py --mesh                       # all out/obj/Fayolle_{shape}.obj
  python evaluate_fayolle.py --mesh dog path/to/mesh.obj  # any one mesh
"""
import csv
import os
import sys
from pathlib import Path
import collections

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE / "gp"))
sys.path.insert(0, str(HERE / "utils"))

import numpy as np
import torch
import trimesh
import gp
import run_gp  # noqa: F401  (patches the cone functions; gp.py stays unchanged)
import tree_from_expression as tfe

from mesh_utils import resample_mesh
from metrics import ShapeMetrics, chamfer_distance, winding_number
from typing import Any, Callable, cast
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from naive_sequence import SDF

SHAPES = ["dog", "hand", "pot", "rod", "sofa", "bunny", "chair", "statue"]
PADDING = 0.05  # must match preproc.padding in config.yaml
SEED = 0
CLIP_MARGIN = 0.0  # no margin, as in utils/create_eval_source.py


def load_target_metrics(shape: str, device: torch.device):
    torch.manual_seed(SEED)
    path = HERE.parent / "datasets" / "shapes" / f"{shape}.obj"
    if not path.exists():
        path = HERE.parent / "datasets" / "shapes_new" / f"{shape}.obj"
    target = cast(trimesh.Trimesh, trimesh.load(path, force="mesh"))
    lo, hi = target.bounds
    pad = (hi - lo) * PADDING
    metrics = ShapeMetrics(target, (lo - pad).tolist(), (hi + pad).tolist(), device=device)
    return target, metrics


# ---------------------------------------------------------------- mesh mode
def score(shape: str, pred_path: Path, device: torch.device) -> dict:
    target, metrics = load_target_metrics(shape, device)
    lo, hi = target.bounds

    pred = cast(trimesh.Trimesh, trimesh.load(pred_path, force="mesh"))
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


# ----------------------------------------------------------------- SDF mode
class _NumpySDF(torch.autograd.Function):
    """Evaluates a numpy SDF on a torch tensor, with a finite-difference gradient so that
    isoext's project_to_surface (which calls torch.autograd.grad) works on it."""

    @staticmethod
    def forward(ctx, p, fn):
        ctx.fn = fn
        ctx.save_for_backward(p)
        x = p.detach().reshape(-1, 3).cpu().numpy().astype(np.float64)
        return torch.from_numpy(fn(x)).to(device=p.device, dtype=p.dtype).reshape(p.shape[:-1])

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None]:
        (grad_out,) = grad_outputs
        (p,) = ctx.saved_tensors
        x = p.detach().reshape(-1, 3).cpu().numpy().astype(np.float64)
        h = 1e-4
        g = np.empty_like(x)
        for k in range(3):
            e = np.zeros(3)
            e[k] = h
            g[:, k] = (ctx.fn(x + e) - ctx.fn(x - e)) / (2 * h)
        g_t = torch.from_numpy(g).to(device=p.device, dtype=p.dtype).reshape(p.shape)
        return grad_out[..., None] * g_t, None

def eval_csg_node(node, prim_map, pts):
    """Evaluate Fayolle's CSG tree (positive inside, negative outside)."""
    label = node.label
    if label in prim_map:
        return prim_map[label].signed_distance(pts)
    elif label == "negation":
        return -eval_csg_node(node.left, prim_map, pts)
    elif label == "union":
        return np.maximum(
            eval_csg_node(node.left, prim_map, pts),
            eval_csg_node(node.right, prim_map, pts),
        )
    elif label == "intersection":
        return np.minimum(
            eval_csg_node(node.left, prim_map, pts),
            eval_csg_node(node.right, prim_map, pts),
        )
    elif label == "subtraction":
        return np.minimum(
            eval_csg_node(node.left, prim_map, pts),
            -eval_csg_node(node.right, prim_map, pts),
        )
    else:
        raise ValueError(f"Unknown CSG node label: {label}")


class FayolleSDF:
    """Fayolle's CSG tree as an SDF-like callable: (..., 3) -> (...), negative inside.

    Fayolle's value is positive inside, so the sign is flipped. The result is clipped to
    the input point cloud's axis-aligned bounding box, as in utils/create_eval_source.py.
    """

    def __init__(self, tree, prim_map, cmin, cmax, eval_csg_node):
        self.tree, self.prim_map = tree, prim_map
        self.cmin, self.cmax = cmin, cmax
        self._eval = eval_csg_node
        self.color = torch.zeros(1)  # reconstruct_sdf only uses this for dtype/device

    def _np_sdf(self, x: np.ndarray) -> np.ndarray:
        X, Y, Z = x[:, 0], x[:, 1], x[:, 2]
        s = self._eval(self.tree, self.prim_map, (X, Y, Z))
        box = np.minimum.reduce([
            X - self.cmin[0], self.cmax[0] - X,
            Y - self.cmin[1], self.cmax[1] - Y,
            Z - self.cmin[2], self.cmax[2] - Z,
        ])
        return -np.minimum(s, box)

    def to(self, to=None, other=None):
        return self  # evaluated on the CPU; outputs are moved to the input's device/dtype

    def __call__(self, p: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, _NumpySDF.apply(p, self._np_sdf))


def load_fayolle_sdf(shape: str, run: str) -> FayolleSDF:
    os.chdir(HERE)  # the paths below are relative to baseline/

    primitives = gp.read_fit(f"out/ransac_segps/{run}-segmented.fit")  # type: ignore[attr-defined]
    prim_map = {f"{p.identifier()}{i}": p for i, p in enumerate(primitives)}

    expr_str = tfe.read_expression_from_file(f"out/csg_trees/{run}_expression.txt")
    tfe.PRIMITIVES = tfe.read_primitives_list(f"out/csg_trees/{run}_primitives.txt")
    preorder = tfe.construct_tree(expr_str)
    tree = tfe.build_tree(collections.deque(preorder))

    xyzn = f"data/{run}.xyzn" if os.path.exists(f"data/{run}.xyzn") else f"data/{shape}.xyzn"
    cloud = np.loadtxt(xyzn)[:, :3]
    return FayolleSDF(tree, prim_map, cloud.min(0) - CLIP_MARGIN, cloud.max(0) + CLIP_MARGIN, eval_csg_node)


def score_sdf(shape: str, run: str, device: torch.device) -> dict:
    sdf = load_fayolle_sdf(shape, run)
    _, metrics = load_target_metrics(shape, device)
    res = metrics(cast("SDF", sdf))  # identical to how the GA is scored
    return {"shape": run, "chamfer": res["chamfer"], "iou": res["iou"]}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = sys.argv[1:]
    use_sdf = "--mesh" not in args
    args = [a for a in args if a not in ("--mesh", "--sdf")]  # --sdf accepted for old commands

    if use_sdf:
        if not args:
            jobs = [(s, s) for s in SHAPES]
        elif len(args) == 1:
            jobs = [(args[0], args[0])]
        elif len(args) == 2:
            jobs = [(args[0], args[1])]
        else:
            sys.exit(__doc__)
    elif len(args) == 2:
        jobs = [(args[0], Path(args[1]))]
    elif not args:
        jobs = [(s, HERE / "out" / "obj" / f"Fayolle_{s}.obj") for s in SHAPES]
    else:
        sys.exit(__doc__)

    rows = []
    for shape, ref in jobs:
        if use_sdf:
            run = str(ref)
            if not (HERE / "out" / "csg_trees" / f"{run}_expression.txt").exists():
                print(f"{run}: expression file not found, skipped")
                continue
            row = score_sdf(shape, run, device)
        else:
            path = Path(ref)
            if not path.exists():
                print(f"{shape}: {path} not found, skipped")
                continue
            row = score(shape, path, device)
        rows.append(row)
        label = row["shape"] if use_sdf else shape
        print(f"{label}\nBest -- Chamfer: {row['chamfer']:.5g}, IoU: {row['iou']:.5g}\n")

    if rows and not args:
        out = HERE / "out" / ("metrics_sdf.csv" if use_sdf else "metrics.csv")
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()