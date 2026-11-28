# main genetic algorithm loop

import torch
import trimesh
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import shutil

from mesh_utils import reconstruct_sdf, resample_mesh
from config import cfg
from model import Population, SDF

shapes = [
    'datasets/shapes/dog.obj',
    'datasets/shapes/hand.obj',
    'datasets/shapes/pot.obj',
    'datasets/shapes/rod.obj',
    'datasets/shapes/sofa.obj'
]

def simpson_index(N: int, n: torch.Tensor):
    return 1 - torch.sum(n*(n - 1)).detach().cpu().item()/(N*(N - 1))

def run(shape: str, out_folder: str):
    folder = Path(out_folder)
    folder.mkdir(exist_ok=True, parents=True)
    
    models_path = folder / cfg.report.models_path
    models_path.mkdir(exist_ok=True, parents=True)
    
    fig_path = folder / "loss_history.png"

    for item in models_path.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    
    if cfg.setup.seed is not None:
        torch.manual_seed(cfg.setup.seed)
        np.random.seed(cfg.setup.seed)

    device = torch.device(cfg.setup.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    dtype = torch.float32

    mesh: trimesh.Trimesh = trimesh.load(shape, force='mesh') # type: ignore
    bounds: tuple[list[float], list[float]] = mesh.bounds
    size = [bounds[1][i] - bounds[0][i] for i in range(3)]
    lower = [(bounds[0][i] - size[i]*cfg.preproc.padding) for i in range(3)]
    upper = [(bounds[1][i] + size[i]*cfg.preproc.padding) for i in range(3)]
    
    if cfg.preproc.resample is None:
        verts = torch.tensor(mesh.vertices, device=device, dtype=dtype).unsqueeze(0)
        normals = torch.tensor(mesh.vertex_normals, device=device, dtype=dtype).unsqueeze(0)
    else:
        tris = torch.tensor(mesh.triangles, device=device, dtype=dtype)
        tri_normals = torch.tensor(mesh.face_normals, device=device, dtype=dtype)
        verts, normals = resample_mesh(tris, tri_normals, cfg.preproc.resample)
        verts = verts.unsqueeze(0)
        normals = normals.unsqueeze(0)

    loss_history = np.zeros((cfg.train.n_iter, cfg.report.summary_count))
    color_history = np.zeros((cfg.train.n_iter, cfg.report.summary_count, 3))

    def callback(iter: int, population: int, species_count: int, species_populations: torch.Tensor, losses: torch.Tensor, colors: torch.Tensor | None, sdfs: list[SDF]):
        """
        Args:
            iter (int): Generation number (starting at 1)
            max_iter (int): Maximum number of generations
            population (int): Overall population
            species_count (int): Number of species in total
            species_populations (torch.Tensor): Population of every species
            losses (torch.Tensor): Losses of top {summary_count} species representatives
            colors (torch.Tensor | None): Rgb colors of top {summary_count} species representatives
            sdfs (list[SDF]): SDF functions of top {summary_count} species representatives
        """
        
        loss_summary = ", ".join([f"{loss:.5g}" for loss in losses.detach().cpu().tolist()])
        node_count = sum(len(sdf.nodes) for sdf in sdfs)/len(sdfs)
        print(f"Generation {iter}/{cfg.train.n_iter} -- Species: {species_count}, Avg Nodes: {node_count:.5g}, Simpson's Index: {simpson_index(population, species_populations):.5g}, Top {cfg.report.summary_count} species:\nLoss: {loss_summary}\n")
        loss_history[iter-1] = losses.detach().cpu().numpy()
        if colors is not None:
            color_history[iter-1] = colors.detach().cpu().numpy()

        if iter % cfg.report.plot_every == 0 or iter == cfg.train.n_iter:
            plot_loss(iter)
            
        if iter % cfg.report.save_every == 0:
            write_model_files(iter, sdfs)


    def plot_loss(iter: int):
        y = loss_history[:iter]
        x = np.repeat(np.arange(iter)[:,None], cfg.report.summary_count, axis=(1))
        rgb = color_history[:iter]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(
            x.ravel(),
            y.ravel(),
            c=rgb.reshape(-1, 3),
            edgecolors="black",
            linewidths=0.6,
            s=36,
            alpha=0.9,
        )
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Population Loss History (Epoch {iter}/{cfg.train.n_iter})")
        ax.grid(True, which="both", linestyle="--", alpha=0.3)

        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        
        print("Loss plot updated.")

    
    def write_model_files(iter: int, sdfs: list[SDF]):
        output_path = models_path/f"iter_{iter}"
        output_path.mkdir(parents=True, exist_ok=True)

        for i, sdf in enumerate(sdfs):
            output_json = output_path.joinpath(f"sdf-{i + 1}.json")
            with output_json.open("w", encoding="utf-8") as f:
                json.dump(sdf.serialize(), f, indent=4)
                
            output_model = output_path.joinpath(f"sdf-{i + 1}.obj")
            verts, tris = reconstruct_sdf(sdf, lower, upper, cfg.report.reconstruction_resolution)
            mesh = trimesh.Trimesh(vertices=verts.detach().cpu().tolist(), faces=tris.detach().cpu().tolist())
            mesh.export(output_model)
            
        print("Models exported")
            
        


    population = Population(device = device, dtype = dtype)

    population.train(verts, callback, normals)

    if cfg.output.steps > 0 and cfg.output.top_k > 0:
        population.refine_top(
            verts,
            normals
        )

    return population
