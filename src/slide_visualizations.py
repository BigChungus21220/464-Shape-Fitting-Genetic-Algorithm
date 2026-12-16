"""
Helper script for generating visualizations used on the slides.
Dog deconstruction, smooth boolean operation showcase
"""

from copy import deepcopy
from typing import Any
from pathlib import Path
import json
from naive_sequence import SDF
from mesh_utils import reconstruct_sdf
import torch
import trimesh
from config import cfg
cfg.load("src/config.yaml")

def generate_model(data: Any, obj_path: Path):
    sdf = SDF.deserialize(data, device="cuda", dtype=torch.float64)
    
    verts, tris = reconstruct_sdf(sdf, (-1.0,-1.0,-1.0), (1.0,1.0,1.0), 200)
    mesh = trimesh.Trimesh(vertices=verts.detach().cpu().tolist(), faces=tris.detach().cpu().tolist())
    mesh.export(obj_path)
    
def parts(model: Any):
    base: Any = {"nodes": [], "color": model["color"]}
    nodes = model["nodes"]
    separate: list[Any] = []
    for node in nodes:
        item = deepcopy(base)
        item["nodes"].append(node)
        separate.append(item)
        
    ranges: list[Any] = []
    for i in range(len(nodes)):
        item = deepcopy(base)
        item["nodes"] = nodes[:i+1]
        ranges.append(item)
        
    return separate + ranges

    
for target in ["visualizations/box.json", "visualizations/sphere.json", "visualizations/subtraction.json", "visualizations/union.json", "visualizations/hard_subtraction.json", "visualizations/hard_union.json"]:
    in_path = Path(target)
    out_path = in_path.with_suffix('.obj')
    with open(in_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    generate_model(data, out_path)
    
    
with open("visualizations/small_dog.json", "r", encoding="utf-8") as file:
    dog_data = json.load(file)
    
base_path = Path("visualizations/small_dog/")
for i, data in enumerate(parts(dog_data)):
    out_path = base_path / f"{i}.obj"
    generate_model(data, out_path)