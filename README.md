# Lagrangian Relaxation Datasets

Instances of the **Multi-Commodity Capacitated Fixed-Charge Network Design** (MCND, also called MC) and
**Generalized Assignment** (GA) problems, together with precomputed features and labels, used to learn
Lagrangian multipliers and bundle-method updates in:

- **[LearningLagrangianMultipliers.jl](https://github.com/FDemelas/Learning_Lagrangian_Multipliers.jl)**:
  F. Demelas, J. Le Roux, M. Lacroix, A. Parmentier,
  *Predicting Lagrangian Multipliers for Mixed Integer Linear Programs*, ICML 2024
  ([PMLR](https://proceedings.mlr.press/v235/demelas24a.html)).
- **BundleNetwork.jl**:
  F. Demelas, A. Frangioni, M. Lacroix, J. Le Roux, E. Traversi, R. Wolfler Calvo,
  *Bundle Network: a Machine Learning-Based Bundle Method*.

The instance data structures, the readers and writers of these files, the continuous relaxation and the
Lagrangian sub-problems are in [Instances.jl](https://github.com/FDemelas/Instances).

If you use these datasets, please cite the works above (BibTeX entries are in [`CITATION.bib`](CITATION.bib)), together with the
original source of the MCND instances (see [References](#references)).

## Contents

| Folder | Name in the papers | Problem | Format | Instances | Size of each instance |
|---|---|---|---|---|---|
| `MCNDsmallCom40/` | MC-Sml-40 | MCND | JSON | 2000 | 20 nodes, 226 arcs, 40 commodities |
| `MCNDsmallComVar/` | MC-Sml-Var | MCND | JSON | 2000 | 20 nodes, 226 arcs, 40–200 commodities |
| `MCNDbigCom40/` | MC-Big-40 | MCND | JSON | 2000 | 30 nodes, 519 arcs, 40 commodities |
| `MCNDbigComVar/` | MC-Big-Var | MCND | JSON | 2000 | 20 nodes / 226 arcs with 40–200 commodities, or 30 nodes / 519 arcs with 40–120 commodities |
| `MCNDfull/` | MCNDfull | MCND | `.dat` (instance only, see [why](#mcnd-instances)) | 1600 | 20, 30 or 50 nodes; 297–1200 arcs; 100–800 commodities |
| `GA/` | GA-10-100 | GA | JSON | 2000 | 10 bins, 100 items |
| `GA_20400/` | GA-20-400 | GA | JSON | 2000 | 20 bins, 400 items |

The train / validation / test splits are not stored here. They are made by the code of each repository.

### MCND instances

The JSON MCND instances are perturbations of the instances `p33`–`p36` (20 nodes, 226 arcs) and `p49`–`p52` (30 nodes,
519 arcs) of the Canad dataset [3]. They keep the graph, the fixed costs and the capacities of the original instance and
draw new origins, destinations, volumes and routing costs (function `modify_instance` in
[Instances.jl](https://github.com/FDemelas/Instances)).

File names are `<base>[x<m>]-<id>.json`:

- `<base>` is the original Canad instance (`p33`, …, `p52`);
- the optional `x<m>` means that the number of commodities is multiplied by `m` (for example, `p33x3` has
  3 × 40 = 120 commodities). Without it the instance keeps the 40 commodities of the original;
- `<id>` is the seed of the perturbation.

`MCNDfull/` holds 40 classes `pN1`…`pN40` with 40 instances each (`pN<class>_<id>.dat`). All the instances of a class have the same size:

| Classes | Nodes | Arcs | Commodities |
|---|---|---|---|
| `pN1`–`pN4` | 20 | 299 | 100 |
| `pN5`–`pN8` | 20 | 298 | 200 |
| `pN9`–`pN12` | 20 | 297 | 400 |
| `pN13`–`pN16` | 20 | 300 | 800 |
| `pN17`–`pN20` | 30 | 599 | 100 |
| `pN21`–`pN24` | 30 | 599 | 200 |
| `pN25`–`pN28` | 30 | 598 | 400 |
| `pN29`–`pN32` | 30 | 597 | 800 |
| `pN33`–`pN36` | 50 | 1200 | 100 |
| `pN37`–`pN40` | 50 | 1200 | 200 |

**Why a different format.** These instances are much larger than the other MCND datasets (up to 1200 arcs and
800 commodities). In the JSON format, the features and labels contain several $|K|\times|A|$ and $|K|\times|N|$ matrices
for each instance. A single file would take up to about 80 MB, and the whole dataset about 45 GB, roughly 20 times
its current size. `MCNDfull/` therefore
stores only the instance, in the compact `.dat` format (see [below](#dat-format-mcndfull)), so the whole folder takes about 2.5 GB.
The features, if needed, can be recomputed from the instance with Instances.jl.
In BundleNetwork.jl, the reference values of the Lagrangian dual for these instances are stored separately
(`golds/MCNDfull/gold.json`).

### GA instances

The GA instances are generated randomly in the style of the classical *type E* instances [4, 5]
(function `generate_GA` in [Instances.jl](https://github.com/FDemelas/Instances)), with $\varepsilon_{ij}, \delta_{ij} \sim U(0,1)$:

$$w_{ij} = 1 - 10 \ln \varepsilon_{ij}, \qquad p_{ij} = \frac{1000}{w_{ij}} - 10\,\delta_{ij}, \qquad c_j = \min\Big(\tfrac{0.8}{|J|}\sum_{i} w_{ij},\ \max_i w_{ij}\Big),$$

and all values are rounded to integers. File names are `e<J><I>-<seed>.json`: `e10100` has 10 bins and 100 items, and
`e20400` has 20 bins and 400 items.

## Problems and Lagrangian relaxations

### MCND

The input is a directed graph $D=(N,A)$, commodities $k\in K$ given by $(o^k, d^k, q^k)$ (origin, destination,
volume), arc capacities $c_{ij}$, fixed costs $f_{ij}$ and unit routing costs $r^k_{ij}$:

$$\min \sum_{k}\sum_{(i,j)} r^k_{ij} x^k_{ij} + \sum_{(i,j)} f_{ij} y_{ij}$$

subject to flow conservation for each node and commodity, $\sum_k x^k_{ij} \le c_{ij} y_{ij}$,
$0 \le x^k_{ij} \le \min(q^k, c_{ij})\, y_{ij}$ and $y_{ij}\in\{0,1\}$.

The **flow-conservation constraints are dualized** with multipliers $\pi^k_i$, one per (commodity, node) pair, which are free in sign.
The Lagrangian sub-problem splits by arc into a continuous knapsack with one binary variable (the "knapsack relaxation").

### GA

The input is a set $I$ of items and a set $J$ of bins, with profits $p_{ij}$, weights $w_{ij}$ and capacities $c_j$:

$$\max \sum_{i}\sum_{j} p_{ij} x_{ij} \quad\text{s.t.}\quad \sum_j x_{ij}\le 1\ \ \forall i,\qquad \sum_i w_{ij}x_{ij}\le c_j\ \ \forall j,\qquad x_{ij}\in\{0,1\}.$$

The **assignment constraints $\sum_j x_{ij}\le 1$ are dualized** with multipliers $\pi_i \ge 0$, one per item.
The sub-problem splits by bin into 0-1 knapsack problems.

## JSON format

Each JSON file is one object with three keys:

```
{
  "instance": { ... },   // the data of the problem
  "features": { ... },   // continuous relaxation and Lagrangian sub-problem at its duals (model inputs)
  "labels":   { ... }    // optimal Lagrangian multipliers and the corresponding sub-problem solution (targets)
}
```

Matrices are stored as nested lists (lists of rows), and the *Shape* column below gives the nesting from the outer list to the inner one.
The JSON readers are `dataLoader` in `LearningLagrangianMultipliers.jl/src/dataStructures/{MCND,GA}/dataset.jl`,
and `my_read_dat_json` / `my_read_ga_json` in BundleNetwork.jl.

The labels (optimal multipliers and the value of the Lagrangian dual) were computed with the bundle method of
SMS++ [6]. The features come from the continuous relaxation, solved with JuMP (`CR` in Instances.jl), and from the Lagrangian
sub-problem evaluated at the duals of the continuous relaxation (`LR` in Instances.jl).

### MCND JSON

Notation: $|N|$ is the number of nodes, $|A|$ the number of arcs and $|K|$ the number of commodities.
**Node indices are 0-based.**

`instance`

| Key | Shape | Description |
|---|---|---|
| `N` | scalar | number of nodes $\lvert N\rvert$ |
| `tail`, `head` | $[\lvert A\rvert]$ | tail and head node of each arc (0-based) |
| `f` | $[\lvert A\rvert]$ | fixed cost $f_{ij}$ of each arc |
| `c` | $[\lvert A\rvert]$ | capacity $c_{ij}$ of each arc |
| `r` | $[\lvert K\rvert][\lvert A\rvert]$ | unit routing cost $r^k_{ij}$ |
| `o`, `d` | $[\lvert K\rvert]$ | origin and destination of each commodity (0-based) |
| `q` | $[\lvert K\rvert]$ | volume of each commodity |

`features` → `linear relaxation` (continuous relaxation)

| Key | Shape | Description |
|---|---|---|
| `value` | scalar | optimal value of the continuous relaxation |
| `x` | $[\lvert K\rvert][\lvert A\rvert]$ | optimal flows $x^k_{ij}$ |
| `y` | $[\lvert A\rvert]$ | optimal design variables $y_{ij}$ |
| `x_rc` | $[\lvert K\rvert][\lvert A\rvert]$ | reduced costs of `x` |
| `y_rc` | $[\lvert A\rvert]$ | reduced costs of `y` |
| `lambda` | $[\lvert K\rvert][\lvert N\rvert]$ | duals of the flow-conservation constraints (sign flipped to match the Lagrangian multipliers) |
| `floow_sp` | $[\lvert K\rvert][\lvert N\rvert]$ | shadow prices of the flow-conservation constraints (the key name has a typo but is kept for compatibility) |
| `mu` | $[\lvert A\rvert]$ | duals of the capacity constraints |
| `cap_sp` | $[\lvert A\rvert]$ | shadow prices of the capacity constraints |

`features` → `knapsack relaxation` (Lagrangian sub-problem with $\pi$ = `lambda`)

| Key | Shape | Description |
|---|---|---|
| `value` | scalar | Lagrangian bound $LR(\pi)$ |
| `x` | $[\lvert K\rvert][\lvert A\rvert]$ | sub-problem flows |
| `y` | $[\lvert A\rvert]$ | sub-problem design variables |
| `L_a` | $[\lvert A\rvert]$ | value of the sub-problem of each arc |

`features` → `shortest paths` (present in the files, but not read by the current loaders)

| Key | Shape | Description |
|---|---|---|
| `distance` | $[\lvert N\rvert][\lvert N\rvert]$ | hop distance between each pair of nodes |
| `origin` | $[\lvert K\rvert][\lvert N\rvert]$ | shortest-path distance from the origin of each commodity to each node |
| `destination` | $[\lvert K\rvert][\lvert N\rvert]$ | shortest-path distance from each node to the destination of each commodity |

`labels`

| Key | Shape | Description |
|---|---|---|
| `pi` | $[\lvert N\rvert][\lvert K\rvert]$ | optimal Lagrangian multipliers $\pi^k_i$. **Note: the nesting is node-major, the transpose of `lambda`** |
| `Ld` | scalar | optimal value of the Lagrangian dual |
| `x` | $[\lvert K\rvert][\lvert A\rvert]$ | sub-problem flows at `pi` |
| `y` | $[\lvert A\rvert]$ | sub-problem design variables at `pi` |
| `La` | $[\lvert A\rvert]$ | value of the sub-problem of each arc at `pi` |

### GA JSON

Notation: $|I|$ is the number of items and $|J|$ the number of bins.

`instance`

| Key | Shape | Description |
|---|---|---|
| `I` | scalar | number of items $\lvert I\rvert$ |
| `J` | scalar | number of bins $\lvert J\rvert$ |
| `p` | $[\lvert J\rvert][\lvert I\rvert]$ | profits; `p[j][i]` $= p_{ij}$ |
| `w` | $[\lvert J\rvert][\lvert I\rvert]$ | weights; `w[j][i]` $= w_{ij}$ |
| `c` | $[\lvert J\rvert]$ | bin capacities |

`features` → `linear relaxation`

| Key | Shape | Description |
|---|---|---|
| `value` | scalar | optimal value of the continuous relaxation |
| `x` | $[\lvert I\rvert][\lvert J\rvert]$ | optimal assignment variables (**item-major**) |
| `x_rc` | $[\lvert I\rvert][\lvert J\rvert]$ | reduced costs of `x` |
| `lambda` | $[\lvert I\rvert][1]$ | duals of the assignment constraints (sign flipped to match the Lagrangian multipliers) |
| `lambda_sp` | $[\lvert I\rvert]$ | shadow prices of the assignment constraints |
| `mu` | $[\lvert J\rvert]$ | duals of the capacity constraints |
| `mu_sp` | $[\lvert J\rvert]$ | shadow prices of the capacity constraints |

`features` → `knapsack relaxation` (Lagrangian sub-problem with $\pi$ = `lambda`)

| Key | Shape | Description |
|---|---|---|
| `value` | scalar | Lagrangian bound $LR(\pi)$ |
| `x` | $[\lvert I\rvert][\lvert J\rvert]$ | sub-problem solution (**item-major**) |

`labels`

| Key | Shape | Description |
|---|---|---|
| `pi` | $[\lvert I\rvert][1]$ | optimal Lagrangian multipliers $\pi_i \ge 0$ |
| `Ld` | scalar | optimal value of the Lagrangian dual |
| `x` | $[\lvert J\rvert][\lvert I\rvert]$ | sub-problem solution at `pi` (**bin-major**, unlike the features) |

## `.dat` format (`MCNDfull/`)

Plain-text, whitespace-separated (tab-separated in practice), with **1-based indices**. This is the format
written by `print_dat` and read by `read_dat` in Instances.jl
(`src/dataStructures/mcnd_instance.jl`).

```
|N|  |A|  |K|                                   # header
# then, for each arc a = 1..|A|:
head  tail  f_a  c_a  |K|                       # arc line
k  r_a^k  min(q^k, c_a)                         # |K| lines, k = 1..|K|: routing cost and flow bound of k on a
# then, for each commodity k = 1..|K|:
k  o^k  -q^k                                    # origin line (negative volume)
k  d^k   q^k                                    # destination line (positive volume)
```

Example (first lines of `MCNDfull/pN10_10.dat`: 20 nodes, 297 arcs, 400 commodities; the first arc goes from node 15 to node 19, with fixed cost 6257 and capacity 595):

```
	20	297	400
	19	15	6257	595	400
	1	6	3
	2	1	14
	...
```

## Loading example (Python)

```python
import json, numpy as np

d = json.load(open("MCNDsmallCom40/p33-100.json"))
ins = d["instance"]
arcs = list(zip(ins["tail"], ins["head"]))          # 0-based (tail, head)
r = np.array(ins["r"])                              # |K| x |A|
pi = np.array(d["labels"]["pi"]).T                  # -> |K| x |N|, same layout as features.linear relaxation.lambda
print(len(arcs), r.shape, pi.shape, d["labels"]["Ld"])
```

In Julia, use the readers of Instances.jl / LearningLagrangianMultipliers.jl (for example `dataLoader(path, cpuMCNDinstanceFactory())`).

## References

1. F. Demelas, J. Le Roux, M. Lacroix, A. Parmentier. *Predicting Lagrangian Multipliers for Mixed Integer Linear
   Programs*. Proceedings of the 41st International Conference on Machine Learning (ICML), PMLR 235:10368–10384, 2024.
   <https://proceedings.mlr.press/v235/demelas24a.html>
2. F. Demelas, A. Frangioni, M. Lacroix, J. Le Roux, E. Traversi, R. Wolfler Calvo. *Bundle Network: a Machine
   Learning-Based Bundle Method*.
3. T. G. Crainic, A. Frangioni, B. Gendron. *Bundle-based relaxation methods for multicommodity capacitated fixed
   charge network design*. Discrete Applied Mathematics 112(1–3):73–99, 2001.
   <https://doi.org/10.1016/S0166-218X(00)00310-3>
4. M. Laguna, J. P. Kelly, J. L. González-Velarde, F. Glover. *Tabu search for the multilevel generalized assignment
   problem*. European Journal of Operational Research 82(1):176–189, 1995.
5. M. Yagiura, T. Ibaraki, F. Glover. *An ejection chain approach for the generalized assignment problem*. INFORMS
   Journal on Computing 16(2):133–151, 2004.
6. SMS++: a Structured Modelling System for (Mathematical) Optimization. <https://gitlab.com/smspp/smspp-project>

Related code:

- LearningLagrangianMultipliers.jl: <https://github.com/FDemelas/Learning_Lagrangian_Multipliers.jl>
- Instances.jl: <https://github.com/FDemelas/Instances>
- BundleNetwork.jl
