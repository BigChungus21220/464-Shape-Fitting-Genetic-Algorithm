"""Chamfer distance and IoU for Fayolle & Pasko reconstructions.

Wraps the CSG tree as an SDF and calls ShapeMetrics exactly as the GA
does (IoU from sdf < 0, Chamfer from a resolution-64 reconstruction of the SDF).
This script was made with the help of Claude, only used to evaluate CD and IoU
"""
import csv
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
import run_gp 
import tree_from_expression as tfe

from metrics import ShapeMetrics
from typing import Any, cast
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from naive_sequence import SDF

SHAPES = ["dog", "hand", "pot", "rod", "sofa", "bunny", "chair", "statue"]
PADDING = 0.05  # must match preproc.padding in config.yaml
SEED = 0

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

    def __init__(self, tree, prim_map, cmin, cmax):
        self.tree, self.prim_map = tree, prim_map
        self.cmin, self.cmax = cmin, cmax
        self.color = torch.zeros(1)  # reconstruct_sdf only uses this for dtype/device

    def _np_sdf(self, x: np.ndarray) -> np.ndarray:
        X, Y, Z = x[:, 0], x[:, 1], x[:, 2]
        s = eval_csg_node(self.tree, self.prim_map, (X, Y, Z))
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
    primitives = gp.read_fit(str(HERE / "out" / "ransac_segps" / f"{run}-segmented.fit"))
    prim_map = {f"{p.identifier()}{i}": p for i, p in enumerate(primitives)}

    expr_str = tfe.read_expression_from_file(str(HERE / "out" / "csg_trees" / f"{run}_expression.txt"))
    tfe.PRIMITIVES = tfe.read_primitives_list(str(HERE / "out" / "csg_trees" / f"{run}_primitives.txt"))
    preorder = tfe.construct_tree(expr_str)
    tree = tfe.build_tree(collections.deque(preorder))

    run_xyzn = HERE / "data" / f"{run}.xyzn"
    xyzn = run_xyzn if run_xyzn.exists() else HERE / "data" / f"{shape}.xyzn"
    cloud = np.loadtxt(xyzn)[:, :3]
    return FayolleSDF(tree, prim_map, cloud.min(0), cloud.max(0))


def score_sdf(shape: str, run: str, device: torch.device) -> dict:
    sdf = load_fayolle_sdf(shape, run)
    _, metrics = load_target_metrics(shape, device)
    res = metrics(cast("SDF", sdf))  
    return {"shape": run, "chamfer": res["chamfer"], "iou": res["iou"]}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = sys.argv[1:]
    
    if not args:
        jobs = [(s, s) for s in SHAPES]
    elif len(args) == 1:
        jobs = [(args[0], args[0])]
    elif len(args) == 2:
        jobs = [(args[0], args[1])]
    else:
        sys.exit(__doc__)

    rows = []
    for shape, run in jobs:
        if not (HERE / "out" / "csg_trees" / f"{run}_expression.txt").exists():
            print(f"{run}: expression file not found, skipped")
            continue
        row = score_sdf(shape, run, device)
        rows.append(row)
        print(f"{row['shape']}\nBest -- Chamfer: {row['chamfer']:.5g}, IoU: {row['iou']:.5g}\n")

    if rows and not args:
        out = HERE / "out" / "metrics_sdf.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()