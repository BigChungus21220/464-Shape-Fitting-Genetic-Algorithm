A genetic algorithm for shape fitting

## Setup

Use python `3.12` or later

Linux with Cuda is required

Create a venv: `py -m venv .venv`

Activate the venv: `.venv/Scripts/activate`

Install the requirements: `pip install -r requirements.txt`

## Usage

# Initial Step

```
python src/main.py <shape name or .obj file path> [-o <output folder>] [-c <config file path>]
```
Or run `python src/ablation.py` to do all ablation studies


# Prune Step

python src/prune_loss_harness.py <search directory path, defaults to ablation> [--mode <batch or single>] [--shape shape name or .obj file path if in single mode] [-c <config file path>]

### Profiling:

`python src/main.py dog -c configs/profiling.yaml -p profiles`

## Project Structure