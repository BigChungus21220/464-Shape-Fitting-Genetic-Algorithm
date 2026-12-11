# entry point: python src/main.py --help

import argparse
from pathlib import Path
from datetime import datetime
import shutil
from torch.profiler import profile, ProfilerActivity

from config import cfg
from train import run

shapes = [
    'datasets/shapes/dog.obj',
    'datasets/shapes/hand.obj',
    'datasets/shapes/pot.obj',
    'datasets/shapes/rod.obj',
    'datasets/shapes/sofa.obj'
]

SHAPE_NAMES = {Path(s).stem: s for s in shapes}

def main():
    parser = argparse.ArgumentParser(description="Fit a shape with a genetic algorithm.")
    parser.add_argument("shape", help=f"one of {list(SHAPE_NAMES)} or a path to a mesh file")
    parser.add_argument("-c", "--config", default="src/config.yaml", help="config file")
    parser.add_argument("-o", "--out-dir", default="output/", help="base output dir; each run writes to <out-dir>/<timestamp>/ (default: output)")
    parser.add_argument("-p", "--profile", default=None, help="where to save profiling results to (no profiling if left out)")
    args = parser.parse_args()

    cfg.load(args.config)
    
    shape = SHAPE_NAMES.get(args.shape, args.shape)
    if not Path(shape).exists():
        raise FileNotFoundError(f"{args.shape} is not a valid path or model shorthand")
    
    # each run gets its own timestamped folder: <out_dir>/<YYYY-MM-DD_HH-MM-SS>/
    run_dir = Path(args.out_dir)/datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.config, run_dir/"config.yaml")
    print(f"Writing output to {run_dir}")

    if args.profile:
        profile_path = Path(args.profile)
        profile_path.mkdir(exist_ok=True, parents=True)
        
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True,) as prof:
            run(shape=shape, run_dir=run_dir)
        prof.export_stacks(args.profile / "cuda_stack.txt", metric="self_cuda_time_total")
        prof.export_stacks(args.profile / "cpu_stack.txt", metric="self_cpu_time_total")
        
    else:
        run(shape=shape, run_dir=run_dir)


if __name__ == "__main__":
    main()
