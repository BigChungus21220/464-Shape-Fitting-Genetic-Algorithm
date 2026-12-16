# Batch harness for prune_loss.py
# python src/prune_loss_batch_harness.py [root ...]
#
# Finds every <root>/**/models/iter_final_refined folder (default root: ablations), prunes each
# sdf json in it against its ground truth shape, and writes <name>-pruned.json and <name>-pruned.obj
# next to the original. It also writes final_pruned_metrics.json to the run folder (the parent of
# "models"), in the format of final_refined_metrics.json plus a "loss" field, one entry per sdf.
# The model name is the folder two levels above "models":
#   ablations/<test>/<trial>/<model name>/<timestamp>/models/iter_final_refined

import argparse
import json
from pathlib import Path

import torch
import trimesh

from config import cfg
from mesh_utils import reconstruct_sdf, remove_double_sided, resample_mesh, resample_mesh_edges
from metrics import ShapeMetrics
from naive_sequence import SDF
from prune_loss import prune_nodes, sdf_loss_no_regularization


def load_target(shape: Path, device: torch.device, dtype: torch.dtype):
    #Target preprocessing from train.run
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
        normals = torch.cat([surf_normals, edge_normals], dim=0).unsqueeze(0)
    return mesh, verts, normals, lower, upper


def load_sdf(path: Path, device: torch.device, dtype: torch.dtype) -> SDF:
    with path.open(encoding="utf-8") as f:
        return SDF.deserialize(json.load(f), device, dtype)


def main():
    parser = argparse.ArgumentParser(description="Prune every final refined sdf found under the given folders.")
    parser.add_argument("roots", nargs="*", default=["ablations"], help="folders to search")
    parser.add_argument("-c", "--config", default="src/config.yaml", help="fallback config for runs without their own config.yaml")
    parser.add_argument("--shapes-dir", default="datasets/shapes", help="folder of ground truth <model name>.obj files")
    parser.add_argument("--tol", type=float, default=0.01, help="allowed relative loss increase")
    parser.add_argument("--overwrite", action="store_true", help="redo files that already have a -pruned.json")
    args = parser.parse_args()

    device = torch.device('cuda') # reconstruct_sdf requires cuda
    dtype = torch.float32
    targets: dict[tuple[str, str], tuple] = {} # (model, config text) -> preprocessed target and its metrics
    failures: list[tuple[Path, str]] = []

    iter_dirs = sorted(d for root in args.roots for d in Path(root).glob("**/models/iter_final_output"))
    print(f"Found {len(iter_dirs)} iter_final_output folders")

    for iter_dir in iter_dirs:
        run_dir = iter_dir.parents[1]
        model = iter_dir.parents[2].name
        shape = Path(args.shapes_dir)/f"{model}.obj"
        if not shape.exists():
            print(f"Skipping {iter_dir}: no ground truth at {shape}")
            continue

        # each run is pruned with its own config, since ablations change the loss and preprocessing
        run_cfg = run_dir/"config.yaml"
        cfg_path = run_cfg if run_cfg.exists() else Path(args.config)
        cfg.load(str(cfg_path))

        key = (model, cfg_path.read_text(encoding="utf-8"))
        if key not in targets:
            if cfg.setup.seed is not None:
                torch.manual_seed(cfg.setup.seed) # same seed and call order as train.run -> same samples
            mesh, verts, normals, lower, upper = load_target(shape, device, dtype)
            targets[key] = (verts, normals, lower, upper, ShapeMetrics(mesh, lower, upper, device=device, dtype=dtype))
        verts, normals, lower, upper, metrics = targets[key]

        results: list[dict | None] = [] # one entry per sdf, in sdf-1, sdf-2, ... order like final_refined_metrics.json
        for json_path in sorted((p for p in iter_dir.glob("*.json") if not p.stem.endswith("-pruned")), key=lambda p: (len(p.stem), p.stem)):
            out_json = json_path.with_name(f"{json_path.stem}-pruned.json")
            out_obj = json_path.with_name(f"{json_path.stem}-pruned.obj")

            try:
                if out_json.exists() and not args.overwrite:
                    pruned = load_sdf(out_json, device, dtype) # already pruned, just (re)measure it
                else:
                    sdf = load_sdf(json_path, device, dtype)
                    pruned, _ = prune_nodes(sdf, verts, normals, args.tol)

                    v, faces = reconstruct_sdf(pruned, lower, upper, cfg.report.reconstruction_resolution)
                    trimesh.Trimesh(vertices=v.detach().cpu().numpy(), faces=faces.detach().cpu().numpy()).export(out_obj)
                    with out_json.open("w", encoding="utf-8") as f: # written last, so its existence marks the file as done
                        json.dump(pruned.serialize(), f, indent=4)
                    print(f"{json_path}: nodes {len(sdf.nodes)} -> {len(pruned.nodes)}, loss {sdf_loss_no_regularization(sdf, verts, normals):.5g} -> {sdf_loss_no_regularization(pruned, verts, normals):.5g}")

                results.append({"loss": sdf_loss_no_regularization(pruned, verts, normals), **metrics(pruned)})
            except Exception as e:
                results.append(None) # keeps the later entries aligned with their sdf numbers
                failures.append((json_path, repr(e)))
                print(f"FAILED {json_path}: {e!r}")

        if results:
            with (run_dir/"final_pruned_metrics.json").open("w", encoding="utf-8") as f:
                json.dump(results, f, indent=4)

    print(f"Done. {len(failures)} failed.")
    for path, err in failures:
        print(f"  {path}: {err}")


if __name__ == "__main__":
    main()