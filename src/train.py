# main genetic algorithm loop

import random
import torch
import trimesh
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import shutil
from metrics import ShapeMetrics

from config import cfg
from model import Population, SDF
from mesh_utils import reconstruct_sdf, remove_double_sided, resample_mesh, resample_mesh_edges

# review: ablation.py has its own copy of this list
shapes = [
    'datasets/shapes/dog.obj',
    'datasets/shapes/hand.obj',
    'datasets/shapes/pot.obj',
    'datasets/shapes/rod.obj',
    'datasets/shapes/sofa.obj'
]

def simpson_index(N: int, n: torch.Tensor):
    return 1 - torch.sum(n*(n - 1)).detach().cpu().item()/(N*(N - 1))

def run(shape: str, run_dir: Path):
    fig_path = run_dir/"loss_history.png"
    models_path = run_dir/"models"
    models_path.mkdir()
    
    
    # review: dead: models_path was just created by mkdir() (which raises if it already exists), so it is always empty
    for item in models_path.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    
    if cfg.setup.seed is not None:
        random.seed(cfg.setup.seed)
        torch.manual_seed(cfg.setup.seed)
        np.random.seed(cfg.setup.seed)

    device = torch.device(cfg.setup.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    dtype = torch.float32


    # mesh loading and preprocessing
    mesh: trimesh.Trimesh = trimesh.load(shape, force='mesh') # type: ignore
    mesh = remove_double_sided(mesh) # otherwise sampled normals point in/out at random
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
        surf_verts, surf_normals = resample_mesh(tris, tri_normals, cfg.preproc.resample.area)
        edge_verts, edge_normals = resample_mesh_edges(tris, tri_normals, cfg.preproc.resample.edges, cfg.preproc.resample.edge_bias)
        verts = torch.cat([surf_verts, edge_verts], dim=0).unsqueeze(0)
        normals = torch.cat([surf_normals, edge_normals], dim=0).unsqueeze(0)



    print("Precomputing target samples for chamfer / IoU metrics...")
    metrics = ShapeMetrics(mesh, lower, upper, device=device, dtype=dtype)
    metrics_path = run_dir/"metrics.csv"
    metrics_fig_path = run_dir/"metrics.png"
    with metrics_path.open("w", encoding="utf-8") as f:
        f.write("generation,loss,chamfer,iou\n")


    # tracking init
    # review: unfilled slots (fewer species than summary_count) stay 0; on the log axis matplotlib just draws them off-screen, so it's harmless, but nan would be cleaner (nit)
    loss_history = np.zeros((cfg.train.n_iter, cfg.report.summary_count))
    chamfer_history = np.full(cfg.train.n_iter, np.nan)
    iou_history = np.full(cfg.train.n_iter, np.nan)
    color_history = np.zeros((cfg.train.n_iter, cfg.report.summary_count, 3))

    # review: `population` param shadows the outer `population` defined below; `iter` shadows the builtin
    def callback(iter: int, population: int, species_count: int, species_populations: torch.Tensor, losses: torch.Tensor, colors: torch.Tensor | None, sdfs: list[SDF]):
        """
        Args:
            iter (int): Generation number (starting at 1)
            population (int): Overall population
            species_count (int): Number of species in total
            species_populations (torch.Tensor): Population of every species
            losses (torch.Tensor): Losses of top {summary_count} species representatives
            colors (torch.Tensor | None): Rgb colors of top {summary_count} species representatives
            sdfs (list[SDF]): SDF functions of top {summary_count} species representatives
        """
        
        # chamfer distance and IoU of the best individual against the target (slow, so not every generation)
        if iter % cfg.report.metrics_every == 0 or iter == 1 or iter == cfg.train.n_iter:
            m = metrics(sdfs[0])
            metrics_line = f"\nBest -- Chamfer: {m['chamfer']:.5g}, IoU: {m['iou']:.5g}"
        else:
            m = {"chamfer": float("nan"), "iou": float("nan")}
            metrics_line = ""
        chamfer_history[iter-1] = m["chamfer"]
        iou_history[iter-1] = m["iou"]
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(f"{iter},{losses[0].item():.8g},{m['chamfer']:.8g},{m['iou']:.8g}\n")

        loss_summary = ", ".join([f"{loss:.5g}" for loss in losses.detach().cpu().tolist()])
        # review: label says 'Avg Nodes', but this only averages the top summary_count species reps, not the population
        node_count = sum(len(sdf.nodes) for sdf in sdfs)/len(sdfs)
        print(f"Generation {iter}/{cfg.train.n_iter} -- Species: {species_count}, Avg Nodes: {node_count:.5g}, Simpson's Index: {simpson_index(population, species_populations):.5g}, Top {cfg.report.summary_count} species:\nLoss: {loss_summary}{metrics_line}\n")
        loss_history[iter-1,:losses.numel()] = losses.detach().cpu().numpy()
        # review: colors is never None (Population.train always passes a tensor, and its Callable type says Tensor), so this check is dead
        if colors is not None:
            color_history[iter-1,:losses.numel()] = colors.detach().cpu().numpy()

        if iter % cfg.report.plot_every == 0 or iter == cfg.train.n_iter:
            plot_loss(iter)
            plot_metrics(iter)
            
        if cfg.report.save_every and iter % cfg.report.save_every == 0: # null disables intermediate model files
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
        # review: x axis is labelled Epoch here and in plot_metrics, but these are generations (the console says Generation)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Population Loss History (Epoch {iter}/{cfg.train.n_iter})")
        ax.grid(True, which="both", linestyle="--", alpha=0.3)

        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        
        print("Loss plot updated.")

    
    def plot_metrics(iter: int):
        done = ~np.isnan(iou_history[:iter]) # generations where metrics were computed
        x = np.arange(1, iter + 1)[done]
        fig, (ax_cd, ax_iou) = plt.subplots(1, 2, figsize=(14, 5))
        ax_cd.plot(x, chamfer_history[:iter][done], marker=".")
        ax_cd.set_yscale("log")
        ax_cd.set_xlabel("Epoch")
        ax_cd.set_ylabel("Chamfer distance")
        ax_cd.set_title("Best individual: Chamfer distance")
        ax_cd.grid(True, which="both", linestyle="--", alpha=0.3)
        ax_iou.plot(x, iou_history[:iter][done], marker=".")
        ax_iou.set_ylim(0, 1)
        ax_iou.set_xlabel("Epoch")
        ax_iou.set_ylabel("IoU")
        ax_iou.set_title("Best individual: IoU")
        ax_iou.grid(True, linestyle="--", alpha=0.3)
        fig.suptitle(f"Metrics (Epoch {iter}/{cfg.train.n_iter})")
        fig.savefig(metrics_fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def write_model_files(iter: int | str, sdfs: list[SDF]):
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
            
        

    extent = (0.5*(verts.amax(dim=1) - verts.amin(dim=1))).max().item() # largest half-width of the target's bounding box
    population = Population(
        std = cfg.init.std*extent,
        p_add = cfg.init.p_add,
        min_nodes = cfg.init.min_nodes,
        max_nodes = cfg.init.max_nodes,
        func_weights = cfg.init.func_weights,
        extent = extent,
        device = device,
        dtype = dtype
    )

    population.train(verts, callback, normals)

    # review: with output.steps == 0 or top_k == 0, no final models or metrics are written at all
    if cfg.output.steps > 0 and cfg.output.top_k > 0:
        population.refine_top(
            verts,
            normals
        )
        refined_sdfs = [
        population.get_individual(i)
            # review: min() is redundant: refine_top already cut the population down to top_k
            for i in range(min(cfg.output.top_k, len(population.population)))
        ]
        write_model_files("final_refined", refined_sdfs)
        final_metrics = [metrics(sdf) for sdf in refined_sdfs]
        for i, m in enumerate(final_metrics):
            print(f"Refined sdf-{i + 1} -- Chamfer: {m['chamfer']:.5g}, IoU: {m['iou']:.5g}")
        with (run_dir/"final_refined_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(final_metrics, f, indent=4)

    return population
