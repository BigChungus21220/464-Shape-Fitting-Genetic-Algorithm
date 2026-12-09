# entry point: python src/main.py --help

import argparse
from pathlib import Path
from datetime import datetime
import shutil

from config import cfg
from train import run, shapes

# review: shape list lives in train.py, and ablation.py keeps a separate copy of the same list
SHAPE_NAMES = {Path(s).stem: s for s in shapes}

def main():
    parser = argparse.ArgumentParser(description="Fit a shape with a genetic algorithm.")
    parser.add_argument("shape", help=f"one of {list(SHAPE_NAMES)} or a path to a mesh file")
    parser.add_argument("-c", "--config", default="src/config.yaml", help="config file")
    parser.add_argument("-o", "--out-dir", default="output/", help="base output dir; each run writes to <out-dir>/<timestamp>/ (default: output)")
    args = parser.parse_args()

    cfg.load(args.config)
    
    shape = SHAPE_NAMES.get(args.shape, args.shape)
    # review: only prints and keeps going: the run dir is created and the run then crashes in trimesh.load. Should exit here
    if not Path(shape).exists():
        print(f"{args.shape} is not a valid path or model shorthand")
    
    # each run gets its own timestamped folder: <out_dir>/<YYYY-MM-DD_HH-MM-SS>/
    run_dir = Path(args.out_dir)/datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.config, run_dir/"config.yaml")
    print(f"Writing output to {run_dir}")

    run(
        shape=shape,
        run_dir=run_dir
    )


if __name__ == "__main__":
    main()
