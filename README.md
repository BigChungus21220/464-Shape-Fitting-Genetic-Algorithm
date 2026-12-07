A genetic algorithm for shape fitting

## Setup

Use python `3.12` or later

Create a venv: `py -m venv .venv`

Activate the venv: `.venv/Scripts/activate`

Install the requirements: `pip install -r requirements.txt`

## Usage

```
python src/main.py <shape name or .obj file path> [-o <output folder>] [-c <config file path>]
```

## TODO
 - play with edge bias more to try to further increase fidelity

## Current strategy

### Fitness Function:

Given a pointcloud with points $p_i$ and normals $n_i$, the fitness of an individual is

$`\text{Fitness}_j = \text{Rank}_j\left(L\right)`$

$`L_j = \sum\left(\text{sdf}_j\left(p_i\right)^2 + \lambda\left(1 - n_i \cdot \nabla\text{sdf}_j\left(p_i\right)\right)^2 \right)`$

Where the sdf of an individual is defined $`\text{sdf}_j = \text{sdf}_{j, C_j}`$

$`\text{sdf}_{j, 1}\left(p_i\right) = s_{j,t} P_{j,i+1}\left(p_i\right)`$

$`\text{sdf}_{j, t+1}\left(p_i\right) = s_{j,t} \text{smin}(\text{sdf}_{j,t}\left(p_i\right), s_{j,t}P_{j,i+1}\left(p_i\right), k_{j, t+1})`$

- $`P_{j, t}: \mathbb{R}^3 \rightarrow \mathbb{R}`$: a primitive sdf function

- $`s_{j,t} \in \{-1, 1\}`$: the sign of the primitive solid

- $`k_{j,t} \in \mathbb{R}`$: the smoothing parameter

- $`C_{j} \in \mathbb{N}`$: the number of genes defined for this individual


### Genes:

Each individual, $j$ has $C_j$ genes:
1. $`P_{j, t}`$: primitive function
2. $`s_{j, t}`$: primitive sign
3. $`X_{j, t}`$: primitive specific parameters
4. $`q_{j, t}`$: rotation
5. $`o_{j, t}`$: translation
6. $`d_{j, t}`$: inflate
7. $`k_{j, t}`$: smoothing


Mutation:
 - Add a random amount to a $X_{j, t}$, $q_{j, t}$, $o_{j, t}$, $d_{j, t}$, or $k_{j, t}$
 - Convert a primitive to another type ($P_{j, t}$), drawn by `func_weights`

Targeted structural mutation (`train.targeted`):
 - Add: sample a target point proportionally to the individual's error, cluster its nearest high error neighbours with the same error sign, fit an oriented bounding box to the cluster (thin axis along the mean target normal, thickness = mean $|\text{sdf}|$), and append it as the last node, additive where material is missing and subtractive where there is too much. The new node stays a box (later conversion mutations can still change its type)
 - Delete: remove a random node

Crossover:
 - Each parent selects each of its genes with a 50% chance to pass of to the child

Selection:
 - probability of selection is proportional to ranking


### Training:
 - use keep best + weighted choice


## Parameter Search & Ablasion

### Parameter Search
 - Run a grid search over population, mutation rate(s)
 - Save the best result to a table, then apply a blur in population, mutation rate space to reduce noise

### Ablasion
 - Test the model with an eikonal constraint
 - Test the model with subsets of the primatives rather than the full set
 - Test the model without smooth boolean operations
 - Test with intermediate gradient descent hybrid approach


## Reading List

Not nessecarily useful

https://doi.org/10.1016/j.cad.2016.01.001
 - points -> segment -> fit via GA
 - explict reconstruction length penalty
https://doi.org/10.1007/978-3-030-94893-1_3
https://doi.org/10.1109/cvpr.2018.00578