A genetic algorithm for shape fitting

## Setup

Use python `3.12` or later 

Linux with cuda is required

Create a venv: `py -m venv .venv`

Activate the venv: `.venv/Scripts/activate`

Install the requirements: `pip install -r requirements.txt`

## Usage

```
python src/main.py <shape name or .obj file path> [-o <output folder>] [-c <config file path>]
```
Or run `python src/ablation.py` to do all ablation studies

### Profiling:

`python src/main.py dog -c configs/profiling.yaml -p profiles`

## Project Structure