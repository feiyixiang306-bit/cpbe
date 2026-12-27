"""Show how a single bridge changes the allocation of a fixed edge budget."""

import argparse
from pathlib import Path

import networkx as nx
import numpy as np

from cpbe import cpbe_frame


def groups(graph):
    bridge = next(nx.bridges(graph))
    categories = {"Bridge": [], "Next to the bridge": [], "Other clique edges": []}
    for u, v, weight in graph.edges(data="weight", default=1):
        overlap = len({u, v}.intersection(bridge))
        key = ("Other clique edges", "Next to the bridge", "Bridge")[overlap]
        categories[key].append(weight)
    return categories


def plot(original, weighted, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, gray, teal, blue = "#112E43", "#637989", "#007A69", "#3275A2"
    fig = plt.figure(figsize=(12, 6.4), facecolor="white")
    fig.text(0.05, 0.90, "How CPBE redistributes 21 units of edge weight",
             fontsize=22, weight="bold", color=ink)
    fig.text(0.05, 0.845, "Two five-node cliques share a single bridge. Line width encodes edge weight.",
             fontsize=13, color=gray)

    theta = np.arange(5) * 2 * np.pi / 5
    left = np.column_stack((np.cos(theta) - 1.55, np.sin(theta)))
    positions = np.vstack((np.roll(left, -1, axis=0), left * [-1, 1]))
    for x, title, graph in [(0.045, "Unit weights", original), (0.525, "CPBE frame", weighted)]:
        ax = fig.add_axes([x, 0.355, 0.43, 0.405])
        ax.set_title(title, fontsize=15, color=ink, weight="bold", pad=6)
        ax.set_aspect("equal")
        ax.set_xlim(-2.7, 2.7)
        ax.set_ylim(-1.3, 1.3)
        ax.axis("off")
        for i, j, weight in graph.edges(data="weight", default=1):
            color = teal if weight > 1.5 else (blue if weight > 1 else "#8599A6")
            ax.plot(*positions[[i, j]].T, lw=3 * weight, color=color, zorder=1)
        ax.scatter(*positions.T, s=160, color=ink, edgecolors="white", linewidth=1.3, zorder=2)
        ax.text(0, 0.18, f"{graph[4][5].get('weight', 1):.3f}", ha="center",
                fontsize=13, weight="bold", color=teal if graph is weighted else ink)

    fig.add_artist(plt.Line2D([0.05, 0.95], [0.327, 0.327], color="#D7E0E6"))
    categories = groups(weighted)
    for x, (title, values), color in zip((0.05, 0.36, 0.67), categories.items(), (teal, blue, gray)):
        fig.text(x, 0.245, title, color=color, fontsize=13, weight="bold")
        fig.text(x, 0.158, f"{len(values)} × {np.mean(values):.4f}", color=ink, fontsize=21)
        fig.text(x, 0.083, f"Total weight   {sum(values):.4f}", color=gray, fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Save the comparison as a PNG")
    args = parser.parse_args()
    graph = nx.barbell_graph(5, 0)
    weighted = cpbe_frame(graph)
    print("Edge group            Count    Mean weight    Total weight")
    for name, values in groups(weighted).items():
        print(f"{name:22} {len(values):4d}    {np.mean(values):11.6f}    {sum(values):12.6f}")
    print(f"Budget: {graph.size():.6f} -> {weighted.size(weight='weight'):.6f}")
    if args.plot:
        plot(graph, weighted, args.plot)


if __name__ == "__main__":
    main()
