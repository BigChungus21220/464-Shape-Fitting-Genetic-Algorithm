# Memetic Algorithm for Implicit Reassembly​

A method for fitting SDF primitives to a mesh using a memetic algorithm.

## Setup

### Requirements

 - Linux
 - Cuda `12.6` or greater
 - Python `3.12` or greater

Create a venv: `py -m venv .venv`

Activate the venv: `.venv/Scripts/activate`

Install the requirements: `pip install -r requirements.txt`

## Usage

### Fitting:

```
python src/main.py <shape name or .obj file path> [-o <output folder>] [-c <config file path>]
```

### Prune Step:

```
python src/prune_loss_harness.py <search directory path, defaults to ablation> [--mode <batch or single>] [--shape <shape name or .obj file path if in single mode>] [-c <config file path>]
```

### Ablation:

```
python src/ablation.py
```

### Profiling:

```
python src/main.py dog -c configs/profiling.yaml -p profiles
```

## Project Structure

```text
.
├─ baseline                 Fayolle and Pasko's [1] implementation
├─ configs                  Extra configuration files
├─ datasets                 Shapes used for testing our method
├─ src
|  ├─ ablation.py           Script for running ablation studies
|  ├─ main.py               Script for running fitting
|  ├─ prune_loss_harness.py Script for running pruning
|  ├─ population.py         Fitting algorithm implementation (This is where most of the work went)
|  ├─ naive_sequence.py     Class representing a single unbatched individual
|  └─ config.yaml           Default configuration
└─ requirements.txt         Pip requirements
```