This folder reproduces Fayolle & Pasko's method: https://github.com/fayolle/csg_recovery_py

`gp/`, `segmentation/` and `utils/` are his code.

`obj_to_xyzn.py`, `run_gp.py`, `mesh_from_vtk.py` and `evaluate_fayolle.py` were written for this project.

## Pre-check
- Install the Python packages: `pip install -r requirements_baseline.txt`
  (his own `requirements.txt` lists only numpy).
- Put the target `.obj` files in `../datasets/shapes` or `../datasets/shapes_new`.

## Shortcut: skip the build

The `.xyzn` files are in `data/` and the `.fit` files are in `out/ransac_segps/`.
With those, you can start at step 3 (genetic programming) with no build. First create
the output folders:

```bash
mkdir -p out/csg_trees out/logs out/obj
```

- `gp/gp.py` reads a `.fit` and an `.xyzn` and writes
  `{shape}_expression.txt` and `{shape}_primitives.txt`, which together define the CSG tree.
- Shapes whose `.fit` contains cones crash in his unmodified
  code because of an indexing bug in `ConePrimitive`. `run_gp.py` applies a runtime fix and
  then calls his `gp.main`, so use it for all shapes.
- `mesh_from_vtk.py` then turns the expression and `.fit` files into meshes in
  `out/obj/` (step 4), clipped to the input point cloud's axis-aligned bounding box.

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
`obj_to_xyzn.py` reads both `../datasets/shapes` and `../datasets/shapes_new`. It also automatically strips duplicate faces and fixes normals before sampling.
It skips shapes that already have a `data/{shape}.xyzn`, because sampling is random and new points would no longer
match the existing `.fit` files. Delete a shape's `.xyzn` to resample it.
```bash
python obj_to_xyzn.py

for s in dog hand pot rod sofa bunny chair statue; do
  bin/ransac_command data/$s.xyzn out/ransac_segps/$s-segmented.segps > out/logs/ransac_$s.txt
done
```

### 3. Genetic programming

```bash
for s in dog hand pot rod sofa bunny chair statue; do
  nohup python -u run_gp.py out/ransac_segps/$s-segmented.fit data/$s.xyzn \
    out/csg_trees/${s}_expression.txt out/csg_trees/${s}_primitives.txt \
    150 3000 0.3 0.3 > out/logs/$s.log 2>&1 &
done
```

The runs are in the background so wait until they finish before proceeding to step 4.
They write their expression files only at the end, so check `out/csg_trees/` to know
when they're done. Can also run this to check them:
```bash
for s in dog hand pot rod sofa bunny chair statue; do
  echo -n "$s: "; grep -E '^[0-9.e+-]+$' out/logs/$s.log | awk 'END{print NR" iters, best "$1}'
done
```

### 4. Reconstruct meshes (for visualization)
```bash
python mesh_from_vtk.py
```

Runs Fayolle's `utils/create_vtk_regular_grid.py`, then applies Marching
Cubes and writes `out/obj/Fayolle_{shape}.obj`. Temporary grid files are written to `/tmp`
and removed after they are read. Shapes with missing input files are skipped.

### 5. Evaluate (Chamfer distance and IoU)
`evaluate_fayolle.py` reuses the metric code in `../src`,
so run it from the main project's environment on a machine with a GPU. By default it wraps the CSG tree as an
SDF and scores it with the same `ShapeMetrics` code as the GA (IoU from `sdf < 0`, Chamfer
from a resolution-64 reconstruction of the SDF). The metric uses random samples (5,000
surface points, 50,000 volume points); this script fixes the seed (`SEED = 0`) so results are
reproducible.

```bash
python evaluate_fayolle.py
```

Scores each shape's CSG tree (`out/ransac_segps/{run}-segmented.fit` and
`out/csg_trees/{run}_expression.txt` / `_primitives.txt`) against
`../datasets/shapes/{shape}.obj` (or `../datasets/shapes_new/{shape}.obj`) and saves `out/metrics_sdf.csv` (shape, chamfer, iou).
Runs without an expression file are skipped.
