from typing import Any
from pathlib import Path
import yaml
import subprocess
import sys
import copy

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

TRIALS = 5

out_base = Path("ablations")
out_base.mkdir(exist_ok=True)

# review: duplicate of train.shapes
shapes = [
    'datasets/shapes/dog.obj',
    'datasets/shapes/hand.obj',
    'datasets/shapes/pot.obj',
    'datasets/shapes/rod.obj',
    'datasets/shapes/sofa.obj'
]

# list of modifications to the base config for each ablation study
ablations: list[tuple[str, dict[str, Any]]] = [
    ("base", {}),
    #("no_resample", {
    #    "preproc": { "resample": None }
    #}),
    ("no_smoothing", {
        "init": { "do_smoothing": False },
        "loss": { "smoothing_weight": 0.0 }
    }),
    *[
        (f"no_class_{name}", {
            # review: hardcoded range(6) and the name list repeat the SDF_FUNCS order in model.py; they get out of sync without any error if a primitive is added or reordered
            "init": { "func_weights": [0.0 if i == idx else 1.0 for idx in range(6)] }
        }) for (i, name) in enumerate(["box", "ring", "segment", "cylinder", "capped_cone", "point"])
    ],
    ("no_convert_mutation", {
        "train": { "convert_p": 0.0 }
    }),
    ("no_targeted_mutation", {
        "train": { "targeted": None }
    }),
    #("no_keep_best", {
    #    "train": { "keep_best": 0 }
    #}),
    #("no_fitness_sharing", {
    #    "train": { "fitness_sharing": False }
    #}),
    # for fair comparison, it makes sense to keep the post-processing stage
    ("no_refinement", {
        "train": { "refine": None }
    }),
    #("no_normal_loss", {
    #    "loss": { "normal_weight": 0.0 }
    #}),
    #("no_complexity_loss", {
    #    "loss": { "node_count_weight": 0.0 }
    #})
]

failing: list[tuple[str, str]] = []
for i, (name, modification) in enumerate(ablations):
    ablation_folder = out_base / name
    ablation_folder.mkdir(exist_ok=True)

    for k in range(TRIALS):
        # review: trial_folder is never mkdir'd, and model_folder.mkdir below has no parents=True, so a fresh ablations/ dir raises FileNotFoundError outside the try. The model_folder assignment here is also dead (overwritten in the shape loop)
        trial_folder = model_folder = ablation_folder / str(k)
        # review: one config path is shared by every trial of an ablation and overwritten each trial; a per-trial path would be safer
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
        for j, shape in enumerate(shapes):
            shape_path = Path(shape)
            model_folder = trial_folder  / shape_path.stem
            model_folder.mkdir(exist_ok=True)
            
            print(f"Fitting {shape} ({j+1}/{len(shapes)})")
            
            # call main
            try:
                # review: `result` is unused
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