# Batch harness for prune_loss.py
# python src/prune_loss_batch_harness.py [root ...]
#
# Finds every <root>/**/models/iter_final_output folder (default root: ablations), prunes each
# sdf json in it against its ground truth shape, and writes <name>-pruned.json and <name>-pruned.obj
# next to the original. It also writes final_pruned_metrics.json to the run folder (the parent of
# "models"), in the format of final_refined_metrics.json plus a "loss" field, one entry per sdf.
# The model name is the folder two levels above "models":
#   ablations/<test>/<trial>/<model name>/<timestamp>/models/iter_final_output
#
# The script is organized top to bottom as: locating files, loading, pruning one sdf, pruning one run, main.

import argparse
import json
from pathlib import Path
from typing import NamedTuple, cast, Any

import torch
import trimesh

from config import cfg
from mesh_utils import reconstruct_sdf, remove_double_sided, resample_mesh, resample_mesh_edges
from metrics import ShapeMetrics
from naive_sequence import SDF
from prune_loss import prune_nodes, sdf_loss_no_regularization

FINAL_DIR_NAME = "iter_final_output" # folder of final sdfs inside each run's models folder
PRUNED_SUFFIX = "-pruned"            # sdf-3.json -> sdf-3-pruned.json / sdf-3-pruned.obj

from main import shapes, SHAPE_NAMES

class Target(NamedTuple):
    """A ground truth shape, preprocessed the way train.run does it, with everything needed to score an sdf against it."""
    verts: torch.Tensor    # (1, V, 3) loss samples
    normals: torch.Tensor  # (1, V, 3)
    lower: list[float]     # reconstruction bounds
    upper: list[float]
    metrics: ShapeMetrics

# ---------------------------------------------------------------- locating files
# Batch Layout: <root>/<test>/<trial>/<model name>/<timestamp>/models/iter_final_output/sdf-N.json
# Single Layout: <root>/models/iter_final_output/sdf-N.json


def find_final_dirs(roots: list[str]) -> list[Path]:
    """Every final sdf folder below the given roots."""
    return sorted(d for root in roots for d in Path(root).glob(f"**/models/{FINAL_DIR_NAME}"))


def run_dir_of(final_dir: Path) -> Path:
    """The <timestamp> folder of a run. It holds config.yaml and the metrics json files."""
    return final_dir.parents[1]


def model_of(final_dir: Path) -> str:
    """The model name, which is also the file name of its ground truth shape."""
    if final_dir.parents[1].name in SHAPE_NAMES:
        return final_dir.parents[1].name
    else:
        return final_dir.parents[2].name


def ground_truth_path(model: str, shapes_dir: str) -> Path:
    return Path(shapes_dir)/f"{model}.obj"


def config_path_of(run_dir: Path, fallback: str) -> Path:
    """The run's own config.yaml if it has one, otherwise the fallback config."""
    run_cfg = run_dir/"config.yaml"
    return run_cfg if run_cfg.exists() else Path(fallback)


def find_sdf_jsons(final_dir: Path) -> list[Path]:
    """The sdf json files in numeric order (sdf-1, sdf-2, ..., sdf-10), skipping already pruned copies."""
    jsons = (p for p in final_dir.glob("*.json") if not p.stem.endswith(PRUNED_SUFFIX))
    return sorted(jsons, key=lambda p: (len(p.stem), p.stem))


def pruned_paths(json_path: Path) -> tuple[Path, Path]:
    """(json, obj) paths that the pruned version of json_path is saved to."""
    return (
        json_path.with_name(f"{json_path.stem}{PRUNED_SUFFIX}.json"),
        json_path.with_name(f"{json_path.stem}{PRUNED_SUFFIX}.obj"),
    )

# ---------------------------------------------------------------- loading

def load_sdf(path: Path, device: torch.device, dtype: torch.dtype) -> SDF:
    with path.open(encoding="utf-8") as f:
        return SDF.deserialize(json.load(f), device, dtype)


def load_target(shape: Path, device: torch.device, dtype: torch.dtype):
    """Target preprocessing from train.run. Depends on the loaded config (padding, resampling)."""
    mesh: trimesh.Trimesh = trimesh.load(shape, force='mesh') # type: ignore
    mesh = remove_double_sided(mesh)
    lo, hi = mesh.bounds
    size = hi - lo
    lower = (lo - size*cfg.preproc.padding).tolist()
    upper = (hi + size*cfg.preproc.padding).tolist()

    if cfg.preproc.resample is None:
        verts = torch.tensor(mesh.vertices, device=device, dtype=dtype).unsqueeze(0)
        normals = torch.tensor(mesh.vertex_normals, device=device, dtype=dtype).unsqueeze(0)
    else:
        tris = torch.tensor(mesh.triangles, device=device, dtype=dtype)
        tri_normals = torch.tensor(mesh.face_normals, device=device, dtype=dtype)
        surf_verts, surf_normals = resample_mesh(tris, tri_normals, cfg.preproc.resample.area)
        edge_verts, edge_normals = resample_mesh_edges(tris, tri_normals, cfg.preproc.resample.edges, cfg.preproc.resample.edge_bias)
        verts = torch.cat([surf_verts, edge_verts], dim=0).unsqueeze(0)
        normals = torch.cat([cast(torch.Tensor, surf_normals), edge_normals], dim=0).unsqueeze(0)
    return mesh, verts, normals, lower, upper


def get_target(model: str, shape: Path, cfg_path: Path, cache: dict[tuple[str, str], Target], device: torch.device, dtype: torch.dtype) -> Target:
    """The preprocessed target for a model, built once per (model, config) and reused by every run that shares them.

    The config at cfg_path must already be loaded into cfg.
    """
    key = (model, cfg_path.read_text(encoding="utf-8"))
    if key not in cache:
        if cfg.setup.seed is not None:
            torch.manual_seed(cfg.setup.seed) # same seed and call order as train.run -> same samples
        mesh, verts, normals, lower, upper = load_target(shape, device, dtype)
        cache[key] = Target(verts, normals, lower, upper, ShapeMetrics(mesh, lower, upper, device=device, dtype=dtype))
    return cache[key]


def target_for_run(final_dir: Path, model: str | None, shape_path: str | None, fallback_config: str, cache: dict[tuple[str, str], Target], device: torch.device, dtype: torch.dtype) -> Target | None:
    """Loads the run's config (each run is pruned with its own, since ablations change the loss and preprocessing)
    and returns its ground truth target, or None if the model has no ground truth shape."""
    shape_path_actual = shape_path
    model_actual = model

    if (shape_path is None or (not Path(shape_path).exists())) and model != None:
        print(f"found model: {model}")
        shape_path_actual = SHAPE_NAMES.get(model, model)
        print(f"Found Shape-Path: {shape_path_actual}")
    elif (shape_path is not None and Path(shape_path).exists()) and model is None:
        model_actual = Path(shape_path).stem
        print(f"found model: {model_actual}")

    if shape_path_actual is None or (not Path(shape_path_actual).exists()):
        print(f"Skipping {final_dir}: no ground provided {shape_path}")
        return None
    

    cfg_path = config_path_of(run_dir_of(final_dir), fallback_config)
    cfg.load(str(cfg_path))
    return get_target(str(model_actual), Path(str(shape_path_actual)), cfg_path, cache, device, dtype)


# ---------------------------------------------------------------- pruning

def loss_of(sdf: SDF, target: Target) -> float:
    return sdf_loss_no_regularization(sdf, target.verts, target.normals)


def save_pruned(pruned: SDF, out_json: Path, out_obj: Path, target: Target) -> None:
    """Writes the reconstructed mesh and the sdf json."""
    vertices, faces = reconstruct_sdf(pruned, target.lower, target.upper, cfg.report.reconstruction_resolution)
    trimesh.Trimesh(vertices=vertices.detach().cpu().numpy(), faces=faces.detach().cpu().numpy()).export(out_obj)
    with out_json.open("w", encoding="utf-8") as f: # written last, so its existence marks the file as done
        json.dump(pruned.serialize(), f, indent=4)


def prune_sdf_file(json_path: Path, target: Target, tol: float, overwrite: bool, device: torch.device, dtype: torch.dtype) -> SDF:
    """The pruned version of the sdf in json_path.

    Prunes and saves it first, unless a -pruned.json already exists (and overwrite is off), in which case that is loaded.
    """
    out_json, out_obj = pruned_paths(json_path)
    if out_json.exists() and not overwrite:
        return load_sdf(out_json, device, dtype) # already pruned, just (re)measure it

    sdf = load_sdf(json_path, device, dtype)
    pruned, _ = prune_nodes(sdf, target.verts, target.normals, tol)
    save_pruned(pruned, out_json, out_obj, target)
    print(f"{json_path}: nodes {len(sdf.nodes)} -> {len(pruned.nodes)}, loss {loss_of(sdf, target):.5g} -> {loss_of(pruned, target):.5g}")
    return pruned


def measure(sdf: SDF, target: Target) -> dict[str, Any]:
    """One entry of final_pruned_metrics.json."""
    return {"loss": loss_of(sdf, target), **target.metrics(sdf)}


def prune_run(final_dir: Path, target: Target, tol: float, overwrite: bool, device: torch.device, dtype: torch.dtype) -> tuple[list[dict[str, Any] | None], list[tuple[Path, str]]]:
    """Prunes every sdf of a run. Returns (metrics per sdf, failures).

    The metrics list has one entry per sdf in sdf-1, sdf-2, ... order like final_refined_metrics.json;
    an sdf that failed gets None, which keeps the later entries aligned with their sdf numbers.
    """
    results: list[dict[str, Any] | None] = []
    failures: list[tuple[Path, str]] = []
    for json_path in find_sdf_jsons(final_dir):
        try:
            pruned = prune_sdf_file(json_path, target, tol, overwrite, device, dtype)
            results.append(measure(pruned, target))
        except Exception as e:
            results.append(None)
            failures.append((json_path, repr(e)))
            print(f"FAILED {json_path}: {e!r}")
    return results, failures


def write_pruned_metrics(run_dir: Path, results: list[dict[str, Any] | None]) -> None:
    with (run_dir/"final_pruned_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)


# ---------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prune final sdf found under the given folders.")
    parser.add_argument("root", nargs="*", default=["ablations"], help="folders to search in batch mode, or run to use in single mode")
    parser.add_argument("--mode",choices=["single", "batch"], default=["batch"], help="whether to act on a single folder (for output), or search for all runs (for ablations)")
    parser.add_argument("-c", "--config", default="src/config.yaml", help="fallback config for runs without their own config.yaml")
    parser.add_argument("--shape", help=f"one of {list(SHAPE_NAMES)} or a path to a mesh file, needed for single mode, not used in batch mode")
    parser.add_argument("--tol", type=float, default=0.01, help="allowed relative loss increase")
    parser.add_argument("--overwrite", action="store_true", help="redo files that already have a -pruned.json")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda') # reconstruct_sdf requires cuda
    dtype = torch.float32
    targets: dict[tuple[str, str], Target] = {} # (model, config text) -> preprocessed target
    failures: list[tuple[Path, str]] = []

    batch_mode = args.mode == "batch"

    if batch_mode:
        final_dirs = find_final_dirs(args.root)
        print(f"Found {len(final_dirs)} {FINAL_DIR_NAME} folders")
    
        for final_dir in final_dirs:
            model = model_of(final_dir)
            target = target_for_run(final_dir, model, None, args.config, targets, device, dtype)
            if target is None:
                continue
    
            results, run_failures = prune_run(final_dir, target, args.tol, args.overwrite, device, dtype)
            failures += run_failures
            if results:
                write_pruned_metrics(run_dir_of(final_dir), results)
    
        print(f"Done. {len(failures)} failed.")
        for path, err in failures:
            print(f"  {path}: {err}")
    else:
        if args.shape == None:
                raise ValueError(f"Single mode requires the --shape argument to be set")
        shape = SHAPE_NAMES.get(args.shape, args.shape)
        print(f"shape: {shape}")
        if (shape is None) or (not Path(shape).exists()):
            raise FileNotFoundError(f"{args.shape} is not a valid path or model shorthand")
        
        final_dirs = find_final_dirs(args.root)
        final_dir = final_dirs[0]

        target = target_for_run(final_dir, None, shape, args.config, targets, device, dtype)
        if target is None:
            raise ValueError(f"Target could not be found")
        results, run_failures = prune_run(final_dir, target, args.tol, args.overwrite, device, dtype)
        failures += run_failures
        if results:
            write_pruned_metrics(run_dir_of(final_dir), results)
        print(f"Done. {len(failures)} failed.")
        for path, err in failures:
            print(f"  {path}: {err}")
        
        




if __name__ == "__main__":
    main()