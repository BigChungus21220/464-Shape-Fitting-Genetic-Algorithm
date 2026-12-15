from typing import Any
from pathlib import Path
import yaml
import subprocess
import sys
import copy

from main import shapes
from sdf import SDF_FUNCS

def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base

base_config = Path("src/config.yaml")
with base_config.open("r", encoding="utf-8") as f:
    base_cfg: dict[str, Any] = yaml.safe_load(f) or {}

TRIALS = 1

out_base = Path("ablations")
out_base.mkdir(parents=True, exist_ok=True)

# list of modifications to the base config for each ablation study
ablations: list[tuple[str, dict[str, Any]]] = [
    ("base", {}),
    #("no_resample", {
    #    "preproc": { "resample": None, },
    #    "setup": { "max_individuals_per_batch": 50 },
    #    "report": {"save_every": None}
    #}),
    #("no_smoothing", {
    #    "init": { "do_smoothing": False },
    #    "loss": { "smoothing_weight": 0.0 }
    #}),
    #*[
    #    (f"no_class_{name}", {
    #        "init": { "func_weights": [0.0 if i == idx else 1.0 for idx in range(len(SDF_FUNCS))] }
    #    }) for (i, (_, _, name)) in enumerate(SDF_FUNCS)
    #],
    #("no_convert_mutation", {
    #    "train": { "convert_p": 0.0 }
    #}),
    #("no_targeted_mutation", {
    #    "train": { "targeted": None }
    #}),
    #("no_keep_best", {
    #    "train": { "keep_best": 0 }
    #}),
    #("no_fitness_sharing", {
    #    "train": { "fitness_sharing": False }
    #}),
    # for fair comparison, it makes sense to keep the post-processing stage
    #("no_refinement", {
    #    "train": { "refine": None }
    #}),
    #("no_normal_loss", {
    #    "loss": { "normal_weight": 0.0 }
    #}),
    #("no_complexity_loss", {
    #    "loss": { "node_count_weight": 0.0 }
    #})
]


shapes_subset = [
    #'datasets/shapes/dog.obj',
    #'datasets/shapes/hand.obj',
    #'datasets/shapes/pot.obj',
    #'datasets/shapes/rod.obj',
    #'datasets/shapes/sofa.obj'
    'datasets/shapes_new/chair.obj',
    'datasets/shapes_new/bunny.obj',
    'datasets/shapes_new/statue.obj'
]

failing: list[tuple[str, str]] = []
for k in range(TRIALS):
    for i, (name, modification) in enumerate(ablations):
        ablation_folder = out_base / name
        ablation_folder.mkdir(parents=True, exist_ok=True)
   
        trial_folder = model_folder = ablation_folder / str(k)
        trial_config = ablation_folder / "config.yaml"
        
        # save modified config
        cfg = deep_update(copy.deepcopy(base_cfg), modification)
        if "setup" in cfg:
            cfg["setup"]["seed"] = k
        else:
            cfg["setup"] = {"seed": k}
        with trial_config.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        
        print(f"Running Ablation {name} ({i+1}/{len(ablations)}), Trial {k+1}/{TRIALS}")
        # run fitting on each model
        for j, shape in enumerate(shapes_subset):
            shape_path = Path(shape)
            model_folder = trial_folder  / shape_path.stem
            model_folder.mkdir(parents=True, exist_ok=True)
            
            print(f"Fitting {shape} ({j+1}/{len(shapes)})")
            
            # call main
            try:
                result = subprocess.run([
                    sys.executable,
                    "src/main.py",
                    shape,
                    "-o", str(model_folder.resolve()),
                    "-c", str(trial_config.resolve()),
                ], capture_output=True, text=True, check=True)
            except subprocess.CalledProcessError as e:
                print(f"Fitting failed on {shape} for ablation {name} with error: {e.returncode}: {e.stderr}")
                failing.append((name, shape))

if len(failing) != 0:            
    print(f"Failing ablations: {failing}")
else:
    print("All ablations finished successfully.")