"""Meshes the CSG trees using Fayolle's own utils.

His create_vtk_regular_grid.py generates C++ for the tree, compiles it and writes a VTK
grid to /tmp (his axis-aligned clipping, no margin). This script adds Marching Cubes and
writes out/obj/Fayolle_{shape}.obj.
Run from baseline/:  python mesh_from_vtk.py [shape ...]
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh
from skimage.measure import marching_cubes
import os

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "obj"


def read_vtk(path):
    """Read the ASCII structured grid written by his sample_expression_grid.cpp."""
    lines = path.read_text().split("\n")
    i = next(k for k, s in enumerate(lines) if s.startswith("DIMENSIONS"))
    dims = tuple(int(v) for v in lines[i].split()[1:])
    n = int(np.prod(dims))
    i = next(k for k, s in enumerate(lines) if s.startswith("POINTS"))
    points = np.array([s.split() for s in lines[i + 1:i + 1 + n]], dtype=float)
    i = next(k for k, s in enumerate(lines) if s.startswith("LOOKUP_TABLE"))
    values = np.array(lines[i + 1:i + 1 + n], dtype=float).reshape(dims)
    return values, points.min(axis=0), points.max(axis=0)


def mesh_shape(shape):
    inputs = [
        HERE / "out" / "ransac_segps" / f"{shape}-segmented.fit",
        HERE / "out" / "csg_trees" / f"{shape}_expression.txt",
        HERE / "data" / f"{shape}.xyzn",
    ]
    missing = [p for p in inputs if not p.exists()]
    if missing:
        print(f"{shape}: skipped, missing {missing[0]}")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    fit, expression, xyzn = (str(p) for p in inputs)
    vtk = Path("/tmp") / f"{os.getuid()}_{shape}.vtk"
    name = f"gen_{shape}"  # his script needs a plain file name and runs inside utils/
    generated = [HERE / "utils" / f"{name}.cpp", HERE / "utils" / name]
    for p in [vtk, *generated]:
        p.unlink(missing_ok=True)  # never reuse output from an earlier run

    subprocess.run(
        [sys.executable, "create_vtk_regular_grid.py", fit, expression, f"{name}.cpp", xyzn, str(vtk)],
        cwd=HERE / "utils", check=True,
    )
    for p in generated:
        p.unlink(missing_ok=True)
    if not vtk.exists():
        print(f"{shape}: no VTK file was written, check the compiler messages above")
        return

    values, lo, hi = read_vtk(vtk)
    vtk.unlink()  # the grid is in memory now
    if values.min() >= 0 or values.max() <= 0:
        print(f"{shape}: values do not cross zero")
        return
    spacing = (hi - lo) / (np.array(values.shape) - 1)
    verts, faces, _, _ = marching_cubes(values, level=0.0, spacing=tuple(spacing))
    # positive inside, so reverse the triangles
    mesh = trimesh.Trimesh(vertices=verts + lo, faces=faces[:, ::-1], process=True)
    out = OUT / f"Fayolle_{shape}.obj"
    mesh.export(out)
    print(f"[OK] {shape} -> {out}")


if __name__ == "__main__":
    for s in sys.argv[1:] or ["dog", "hand", "pot", "rod", "sofa", "bunny", "chair", "statue"]:
        mesh_shape(s)