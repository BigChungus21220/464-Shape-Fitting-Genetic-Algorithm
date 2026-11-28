# entry point: python src/main.py --help

import argparse
from pathlib import Path

from config import cfg
from train import run, shapes

SHAPE_NAMES = {Path(s).stem: s for s in shapes}

def main():
    parser = argparse.ArgumentParser(description="Fit a shape with a genetic algorithm.")
    parser.add_argument("shape", help=f"one of {list(SHAPE_NAMES)} or a path to a mesh file")
    parser.add_argument("-c", "--config", default="src/config.yaml", help="config file")
    parser.add_argument("-o", "--out", default="output/", help="output folder")
    args = parser.parse_args()
    
    cfg.load(args.config)

    run(
        shape=SHAPE_NAMES.get(args.shape, args.shape),
        out_folder=args.out
    )


if __name__ == "__main__":
    main()
