# CPBE · Edge reweighting for spectral graph filters

How much weight should a graph filter give the only edge connecting two dense groups? Cut-Complete Poisson-Biharmonic Edge Reweighting (CPBE) measures how differently the endpoints of each edge respond to sources across the graph. It then redistributes a fixed amount of weight over the existing edges.

On two five-node cliques joined by one bridge, the bridge weight rises from **1 to 2.8353**. Its eight neighboring edges also gain weight. The other twelve edges give up 3.04 units between them, keeping the total at 21.

![Two barbell graphs with identical edges. CPBE raises the bridge weight and preserves the total weight of 21.](figures/bridge.png)

## Run the example

Use Python 3.10 or later. The [demo](demo.py) constructs the graph locally and prints the weight of each edge group. Matplotlib is only needed to draw the figure.

```bash
python -m pip install -r requirements.txt
python demo.py --plot figures/bridge.png
python -m unittest -v
```

## Use CPBE with NetworkX

```python
import networkx as nx
from cpbe import cpbe_frame

graph = nx.barbell_graph(5, 0)
weighted = cpbe_frame(graph, rho=0.75, chi=0.75)
print(round(weighted[4][5]["weight"], 6))       # 2.835266
print(round(weighted.size(weight="weight"), 6))  # 21.0
```

[`cpbe_frame`](cpbe.py) returns a copy with the original node labels and edges. Each edge stores its `curvature`, `frame_energy` and final `weight`. Each node stores its `source_intensity`. The input must be a connected, simple, undirected graph with at least one edge and unit weights.

## How the frame works

1. **Choose source intensities.** For edge $(i,j)$, let $k_{ij}=4-d_i-d_j+3t_{ij}$, where $t_{ij}$ counts triangles containing that edge. Average $b/(1+b)$ over incident edges at each node, with $b=\max(0,-k_{ij})$. Add 0.001 and normalize to mean one. The parameter `chi` mixes this vector with a uniform source intensity. Setting `chi=0` gives every source the same weight.
2. **Solve a Poisson equation for every source.** Let $L$ be the unweighted Laplacian and $J$ the matrix with every entry equal to $1/n$. Solving $(L+J)P=I-J$ gives the zero-mean response matrix $P=L^+$. Column $s$ describes the response to injecting one unit at node $s$ and removing it uniformly across all nodes.
3. **Score the edges.** With source intensities $a_s$, the energy of an edge is $E_{ij}=\sum_s a_s(P_{is}-P_{js})^2$. The score $s_e=2E_e/(E_e+\bar E)$ compares that energy to the mean over all edges.
4. **Redistribute the weight.** For $m$ edges, set $w_e=1-\rho+\rho m\,\mathrm{softmax}(s)_e$. The weights sum to $m$. The default `rho=0.75` reserves 0.25 per edge. Set `rho=0` to recover unit weights.

The dense solve takes $O(n^3)$ time and $O(n^2)$ memory. This implementation targets small graphs. The [numerical tests](test_cpbe.py) compare the result with an independent spectral pseudoinverse, check the weighted Laplacian and verify that relabeling the nodes preserves the edge weights.

## Earlier node classification experiments

An earlier ChebNet experiment compared the CPBE frame with unit edge weights. Both runs used the same hyperparameters selected for the unit-weight baseline and the same three initialization seeds per split.

| Dataset | Unit weights | CPBE frame | Mean paired change |
|---|---:|---:|---:|
| Texas | 74.32% | 78.56% | +4.23 percentage points |
| Cornell | 68.47% | 69.91% | +1.44 percentage points |

The table reports mean test accuracy over ten public Geom-GCN splits per dataset. Paired changes use unrounded values. Each split has 37 test nodes, and the splits overlap. The synthetic example reproduces the edge calculation only. It does not train ChebNet.
