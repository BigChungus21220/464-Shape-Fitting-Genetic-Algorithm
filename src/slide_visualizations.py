from pathlib import Path
import json
from model import SDF
from mesh_utils import reconstruct_sdf
import torch
import trimesh
from config import cfg
cfg.load("src/config.yaml")

def generate_model(json_path: Path, obj_path: Path):
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    sdf = SDF.deserialize(data, device="cuda", dtype=torch.float64)
    
    verts, tris = reconstruct_sdf(sdf, (-1.0,-1.0,-1.0), (1.0,1.0,1.0), 200)
    mesh = trimesh.Trimesh(vertices=verts.detach().cpu().tolist(), faces=tris.detach().cpu().tolist())
    mesh.export(obj_path)
    
for target in ["visualizations/box.json", "visualizations/sphere.json", "visualizations/subtraction.json", "visualizations/union.json", "visualizations/hard_subtraction.json", "visualizations/hard_union.json"]:
    in_path = Path(target)
    out_path = in_path.with_suffix('.obj')
    generate_model(in_path, out_path)