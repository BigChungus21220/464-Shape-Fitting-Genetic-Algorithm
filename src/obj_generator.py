"""Generates a colored model from a deconstruction file"""

import argparse
from pathlib import Path
import json
from naive_sequence import SDF
from mesh_utils import reconstruct_sdf
import torch
import trimesh

def main():
    parser = argparse.ArgumentParser(description="Generate a fancy colored obj.")
    parser.add_argument("models", nargs="+", help="List of json files to render")
    args = parser.parse_args()

    for model in args.models:
        model_path = Path(model)
        if model_path.suffix != ".json":
            print(f"{model_path}: not a json file")
        out_path = model_path.with_suffix(".obj")
        with open(model_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        sdf = SDF.deserialize(data, device="cuda", dtype=torch.float64)
        verts, tris = reconstruct_sdf(sdf, tuple(sdf.bounds[0]), tuple(sdf.bounds[1]), 200)
        vert_colors = sdf.colored(verts)
        mesh = trimesh.Trimesh(
            vertices=verts.detach().cpu().numpy(),
            faces=tris.detach().cpu().numpy(),
            vertex_colors=vert_colors.detach().cpu().numpy(),
        )
        mesh.export(out_path)


if __name__ == "__main__":
    main()
