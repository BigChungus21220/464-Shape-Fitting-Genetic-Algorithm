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

To run the reconstruction run the fitting step then pruning step sequentially. The ablation and profiling steps are separate and not required. 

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
├─ baseline                 Fayolle and Pasko's [1] implementation (read README_baseline.md to test)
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

## Troubleshooting

`isoext` might fail to compile due to missing a C++ compiler or failing to build because of CUDA 13.

Install the prebuilt wheel instead:

```bash
pip install torch==2.6.0+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install isoext==1.0.0 --only-binary=isoext --extra-index-url https://guangyancai.github.io/isoext/whl/cu126
pip install -r requirements.txt
```

## References

[1] P.-A. Fayolle and A. Pasko, “An evolutionary approach to the extraction of object construction trees from 3D point clouds,” Comput.-Aided Des., vol. 74, pp. 1–17, May 2016, doi: 10.1016/j.cad.2016.01.001.

[2] A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library.” [Online]. Available: https://arxiv.org/abs/1912.01703

[3] G. Cai, “isoext.” Sep. 2026. [Online]. Available: https://github.com/GuangyanCai/isoext
