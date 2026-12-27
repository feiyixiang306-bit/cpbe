"""Numerical and structural tests for the CPBE frame."""

import unittest

import networkx as nx
import numpy as np

from cpbe import cpbe_frame


class FrameTests(unittest.TestCase):
    def test_spectral_reference(self):
        # An independent eigensolver and scalar sums check the dense solve,
        # curvature, source scaling, energy and final budget allocation.
        g = nx.barbell_graph(4, 2)
        g.add_edge(0, 4)
        g.add_edge(2, 5)
        out = cpbe_frame(g, chi=0.6, rho=0.3)
        adjacency = nx.to_numpy_array(g, nodelist=range(len(g)))
        lap = np.diag(adjacency.sum(axis=0)) - adjacency
        green = np.linalg.pinv(lap, hermitian=True)
        local = []
        for i in range(len(g)):
            terms = []
            for j in g[i]:
                common = len(set(g[i]) & set(g[j]))
                k = 4 - g.degree(i) - g.degree(j) + 3 * common
                self.assertEqual(k, out[i][j]["curvature"])
                terms.append(0 if k >= 0 else -k / (1 - k))
            local.append(sum(terms) / len(terms))
        intensity = 0.4 + 0.6 * (np.array(local) + 0.001) / (np.mean(local) + 0.001)
        np.testing.assert_allclose([out.nodes[i]["source_intensity"] for i in range(len(g))],
                                   intensity, atol=1e-12, rtol=0)
        energies = []
        for i, j in g.edges:
            value = sum(intensity[s] * (green[i, s] - green[j, s]) ** 2 for s in g)
            self.assertAlmostEqual(out[i][j]["frame_energy"], value, places=11)
            energies.append(value)
        scores = [np.exp(2 * e / (e + np.mean(energies))) for e in energies]
        for (i, j), score in zip(g.edges, scores, strict=True):
            expected = 0.7 + 0.3 * g.number_of_edges() * score / sum(scores)
            self.assertAlmostEqual(out[i][j]["weight"], expected, places=11)

    def test_bridge_and_input_preservation(self):
        graph = nx.barbell_graph(5, 0)
        out = cpbe_frame(graph)
        self.assertAlmostEqual(out[4][5]["weight"], 2.8352663057, places=9)
        self.assertTrue(all(not data for _, _, data in graph.edges(data=True)))
        self.assertTrue(all(not data for _, data in graph.nodes(data=True)))

    def test_laplacian_and_budget(self):
        for graph in (nx.path_graph(2), nx.path_graph(11), nx.wheel_graph(8),
                      nx.complete_graph(9), nx.barbell_graph(5, 1)):
            for rho in (0, 0.75, 1):
                with self.subTest(n=len(graph), rho=rho):
                    out = cpbe_frame(graph, rho=rho)
                    a = nx.to_numpy_array(out)
                    np.testing.assert_array_equal(a > 0, nx.to_numpy_array(graph) > 0)
                    self.assertAlmostEqual(a.sum() / 2, graph.number_of_edges())
                    self.assertGreaterEqual(a[a > 0].min(), 1 - rho)
                    lap = np.diag(a.sum(axis=1)) - a
                    np.testing.assert_allclose(lap, lap.T)
                    np.testing.assert_allclose(lap.sum(axis=1), 0, atol=1e-12)
                    self.assertGreater(np.linalg.eigvalsh(lap).min(), -1e-12)
                    if rho == 0:
                        np.testing.assert_array_equal(a, nx.to_numpy_array(graph))

    def test_symmetric_graphs_stay_uniform(self):
        for g in (nx.cycle_graph(11), nx.complete_graph(7), nx.star_graph(6)):
            np.testing.assert_allclose(nx.to_numpy_array(cpbe_frame(g)), nx.to_numpy_array(g),
                                       atol=1e-12, rtol=0)

    def test_relabeling_and_reversed_insertion_order(self):
        g = nx.barbell_graph(4, 1)
        labels = {i: f"vertex-{(5 * i) % len(g)}" for i in g}
        h = nx.Graph()
        h.add_nodes_from(reversed(list(labels.values())))
        h.add_edges_from((labels[u], labels[v]) for u, v in g.edges)
        a = nx.to_numpy_array(cpbe_frame(g))
        b = nx.to_numpy_array(cpbe_frame(h), nodelist=[labels[i] for i in g])
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)

    def test_invalid_inputs(self):
        weighted = nx.path_graph(3)
        weighted[0][1]["weight"] = 2
        loop = nx.path_graph(2)
        loop.add_edge(1, 1)
        disconnected = nx.path_graph(3)
        disconnected.add_node(3)
        for g in (weighted, loop, disconnected, nx.Graph(), nx.MultiGraph(), nx.DiGraph()):
            with self.assertRaises(ValueError):
                cpbe_frame(g)
        for params in ({"rho": -0.1}, {"rho": 1.1}, {"chi": 1}, {"chi": np.nan}):
            with self.assertRaises(ValueError):
                cpbe_frame(nx.path_graph(3), **params)


if __name__ == "__main__":
    unittest.main()
