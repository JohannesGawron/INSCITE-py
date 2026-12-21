"""Tests for the package's top-level exports (`inscite_py/__init__.py`)."""

import pytest

import inscite_py
from inscite_py.cli import Inscite
from inscite_py.model import CappseqModel, SingleCellModel
from inscite_py.simulate import SimulationData, SingleCellSimulation
from inscite_py.tree import Tree
from inscite_py.tree_search import MutationTreeMCMC

EXPORTS = {
    "CappseqModel": CappseqModel,
    "Inscite": Inscite,
    "MutationTreeMCMC": MutationTreeMCMC,
    "SimulationData": SimulationData,
    "SingleCellModel": SingleCellModel,
    "SingleCellSimulation": SingleCellSimulation,
    "Tree": Tree,
}


@pytest.mark.parametrize("name", sorted(EXPORTS))
def test_the_package_exports_its_entry_points(name):
    """Each name is importable from `inscite_py` and is the object its module
    defines, not a copy or a different class of the same name."""
    assert getattr(inscite_py, name) is EXPORTS[name]


def test_all_lists_exactly_the_exports_and_the_version():
    assert sorted(inscite_py.__all__) == sorted([*EXPORTS, "__version__"])
