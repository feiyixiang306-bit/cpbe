"""Cut-complete Poisson-biharmonic edge reweighting for small graphs."""

import networkx as nx
import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]


def _poisson_responses(adjacency: Matrix) -> Matrix:
    """Solve L P = I - J with zero column means, where J = 11ᵀ/n."""
    n = len(adjacency)
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    # A connected graph has just one null direction. Adding J fixes its
    # eigenvalue at one and leaves the zero-mean subspace unchanged.
    return np.linalg.solve(laplacian + 1.0 / n, np.eye(n) - 1.0 / n)


def _edge_energies(frame: Matrix, u: np.ndarray, v: np.ndarray) -> Matrix:
    """Compute squared row distances without allocating an m by n array."""
    energy = np.empty(len(u))
    batch_size = len(frame)
    for start in range(0, len(u), batch_size):
        part = slice(start, start + batch_size)
        difference = frame[u[part]] - frame[v[part]]
        energy[part] = np.einsum("ij,ij->i", difference, difference)
    return energy


def cpbe_frame(graph: nx.Graph, *, rho: float = 0.75, chi: float = 0.75) -> nx.Graph:
    """Return a weighted copy of a connected, simple, undirected unit graph.

    rho controls the fraction of edge weight redistributed by the scores.
    chi mixes the uniform source intensity with a curvature-based intensity.
    Nodes retain their labels. Each edge gets weight, curvature and frame_energy
    attributes, and each node gets a source_intensity attribute.
    """
    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError("Expected a simple undirected graph without self-loops")
    if not graph.number_of_edges() or not nx.is_connected(graph):
        raise ValueError("Expected a connected graph with at least one edge")
    if any(weight != 1 for _, _, weight in graph.edges(data="weight", default=1)):
        raise ValueError("Input edges must have unit weight")
    if not 0 <= rho <= 1 or not 0 <= chi < 1:
        raise ValueError("Expected 0 <= rho <= 1 and 0 <= chi < 1")

    nodes = list(graph)
    adjacency = nx.to_numpy_array(graph, nodelist=nodes, weight=None)
    u, v = np.triu(adjacency, k=1).nonzero()
    degree = adjacency.sum(axis=1)

    # On an existing edge, the two-step walks count incident triangles.
    triangles = (adjacency @ adjacency)[u, v]
    curvature = 4 - degree[u] - degree[v] + 3 * triangles
    negative = np.maximum(0.0, -curvature)
    penalty = negative / (1 + negative)
    incident = np.bincount(u, penalty, minlength=len(nodes))
    incident += np.bincount(v, penalty, minlength=len(nodes))
    local = incident / degree + 1e-3
    intensity = (1 - chi) + chi * local / local.mean()

    frame = _poisson_responses(adjacency) * np.sqrt(intensity)
    energy = _edge_energies(frame, u, v)
    score = 2 * energy / (energy + energy.mean())
    # Scores lie in [0, 2]. Reserving 1-rho on every edge fixes the floor.
    allocation = np.exp(score)
    weights = (1 - rho) + rho * allocation / allocation.mean()

    result = graph.copy()
    for index, node in enumerate(nodes):
        result.nodes[node]["source_intensity"] = float(intensity[index])
    for k, (i, j) in enumerate(zip(u, v, strict=True)):
        result[nodes[i]][nodes[j]].update(
            weight=float(weights[k]),
            curvature=float(curvature[k]),
            frame_energy=float(energy[k]),
        )
    return result
