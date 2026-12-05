"""Port of tests/testthat/test-plot_pltree.R."""
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

from pyplackettluce import pltree
from pyplackettluce.datasets import beans
from pygosset import build_tree_branches, plot_tree, rank_tricot


@pytest.fixture(scope="module")
def tree():
    b = beans()
    G = rank_tricot(b, items=[1, 2, 3], input=[4, 5], group=True, additional_rank=b.iloc[:, 5:8])
    pld = b[["maxTN", "season", "lon"]].assign(G=list(G))
    t = pltree("G ~ maxTN + season + lon", data=pld)
    if len(t) == 1:
        pytest.skip("tree has no split")
    return t


def test_tree_branches_are_drawn(tree):
    ax, nodes, edges = build_tree_branches(tree)
    assert len(edges) == len(tree) - 1


def test_terminal_nodes_align_with_the_node_panels(tree):
    ax, nodes, edges = build_tree_branches(tree)
    ends = edges.loc[~edges["to"].isin(edges["frm"]), "to"]
    xs = nodes.set_index("id").loc[ends, "x"].sort_values().to_numpy()
    n = len(tree.nodeids(terminal=True))
    assert np.allclose(xs, (np.arange(1, n + 1) - 0.5) / n)


def test_inner_nodes_show_the_splitting_variable_and_node_id(tree):
    _, nodes, _ = build_tree_branches(tree)
    inner = nodes[~nodes.terminal]
    term = tree.nodeids(terminal=True)
    assert set(inner["id"]) == {i for i in tree.nodeids() if i not in term}
    assert set(inner["splitvar"]) <= {"maxTN", "season", "lon"}


def test_plot_on_a_pltree_returns_a_figure(tree):
    fig = plot_tree(tree)
    fig.canvas.draw()
