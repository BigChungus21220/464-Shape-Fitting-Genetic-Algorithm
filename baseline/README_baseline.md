This folder reproduces Fayolle & Pasko's method: https://github.com/fayolle/csg_recovery_py
`gp/`, `segmentation/` and `utils/` are his code (`gp/gp.py` is unmodified).

`obj_to_xyzn.py`, `run_gp.py`, `mesh_from_vtk.py` and `evaluate_fayolle.py` were written for this project.

## Pre-check
- Install the Python packages: `pip install -r requirements_baseline.txt`
  (his own `requirements.txt` lists only numpy).
- Put the target `.obj` files in `../datasets/shapes`.

## Shortcut: skip the build

The `.xyzn` files are in `data/` and the `.fit` files are in `out/ransac_segps/`.
With those, you can start at step 3 (genetic programming) with no build. First create
the output folders:

```bash
mkdir -p out/csg_trees out/logs out/obj
```

- `gp/gp.py` is Fayolle's, unmodified. It reads a `.fit` and an `.xyzn` and writes
  `{shape}_expression.txt` and `{shape}_primitives.txt`, which together define the CSG tree.
- Shapes whose `.fit` contains cones (typically dog, hand, pot, sofa) crash in his unmodified
  code because of an indexing bug in `ConePrimitive`. `run_gp.py` applies a runtime fix and
  then calls his `gp.main` (and is a no-op if a `.fit` has no cones), so use it for all shapes.
- `mesh_from_vtk.py` then turns the expression and `.fit` files into meshes in
  `out/obj/` (step 4), clipped to the input point cloud's axis-aligned bounding box with no margin.

## Steps
Commands are for a bash shell (Linux). PowerShell users need to adapt them.

### 1. Build segmentation program
```bash
mkdir -p bin data out/ransac_segps out/csg_trees out/logs out/obj
cd segmentation
mkdir -p build_linux && cd build_linux
cmake .. && make
cp ransac_command ../../bin/     # the binary name may differ; check what make produced
cd ../..
```

### 2. Convert meshes to points, then segment
`obj_to_xyzn.py` also automatically strips duplicate faces and fixes normals before sampling.
```bash
python obj_to_xyzn.py

for s in dog hand pot rod sofa; do
  bin/ransac_command data/$s.xyzn out/ransac_segps/$s-segmented.segps > out/logs/ransac_$s.txt
done
```

### 3. Genetic programming
Some shapes may need cones, so use `run_gp.py` just in case:

```bash
for s in rod pot dog hand sofa; do
  nohup python -u run_gp.py out/ransac_segps/$s-segmented.fit data/$s.xyzn \
    out/csg_trees/${s}_expression.txt out/csg_trees/${s}_primitives.txt \
    150 3000 0.3 0.3 > out/logs/$s.log 2>&1 &
done
```

The runs are in the background so wait until they finish before proceeding to step 4.
They write their expression files only at the end, so check `out/csg_trees/` to know
when they're done. Can also run this to check them:
```bash
for s in rod pot dog hand sofa; do
  echo -n "$s: "; grep -E '^[0-9.e+-]+$' out/logs/$s.log | awk 'END{print NR" iters, best "$1}'
done
```

### 4. Reconstruct meshes (for visualization)
```bash
python mesh_from_vtk.py
```

Runs Fayolle's `utils/create_vtk_regular_grid.py` (needs `g++`), then applies Marching
Cubes and writes `out/obj/Fayolle_{shape}.obj`. Temporary grid files are written to `/tmp`
and removed after they are read. Shapes with missing input files are skipped.

### 5. Evaluate (Chamfer and IoU)
`evaluate_fayolle.py` was written for this project. It reuses the metric code in `../src`,
so run it from the main project's environment (its `requirements.txt`, not only
`requirements_baseline.txt`) on a machine with a GPU. By default it wraps the CSG tree as an
SDF and scores it with the same `ShapeMetrics` code as the GA (IoU from `sdf < 0`, Chamfer
from a resolution-64 reconstruction of the SDF). The metric uses random samples (5,000
surface points, 50,000 volume points); this script fixes the seed (`SEED = 0`) so results are
reproducible, but the GA's own logged metrics are not seeded the same way, so its samples
differ slightly. Differences from sampling are small (about 0.005 in Chamfer and 0.003 in
IoU).

```bash
python evaluate_fayolle.py
```

Scores each shape's CSG tree (`out/ransac_segps/{run}-segmented.fit` and
`out/csg_trees/{run}_expression.txt` / `_primitives.txt`) against
`../datasets/shapes/{shape}.obj` and saves `out/metrics_sdf.csv` (shape, chamfer, iou).
Runs without an expression file are skipped. Lower Chamfer and higher IoU are better.

## gp.py vs run_gp.py

`gp/gp.py` is Fayolle's, unmodified. When a `.fit` file contains cone primitives, his
`ConePrimitive.distance` and `signed_distance` crash because they assign a full-size
array into a boolean-masked slice (`res[idx] = -np.sqrt(sqrs)`). Shapes without cones
(such as `rod`) are unaffected, though RANSAC may detect cones on `pot` depending on the
sampled point cloud.

`run_gp.py` is a wrapper run in place of `gp.py`. It replaces those two cone methods at
runtime with corrected versions that assign only the selected points (`res[idx] = slen[idx]`
in `distance`, `res[idx] = -slen[idx]` in `signed_distance`) and then calls his `gp.main`
with the same arguments, so the rest of the algorithm is his code. When a `.fit` file has
no cones, the patch is a no-op, so `run_gp.py` is safe to use for all shapes.
`evaluate_fayolle.py` imports it so evaluation uses the corrected cone functions. Meshing
(`mesh_from_vtk.py`) uses the C++ primitives in `utils/` and does not need the patch.
