import copy

import pytest

BASE = {
    "name": "demo",
    "tester": "simulator",
    "seed": 1,
    "batch_size": 4,
    "worst_fabric_weight": 0.5,
    "shape": {
        "template": "ridges",
        "parameters": {
            "width": 20,
            "length": 30,
            "base": 6,
            "edge_radius": 1,
            "depth": [0.4, 3],
            "pitch": [1.5, 8],
            "crest": [0.4, 2],
        },
    },
    "mount": {"hole_diameter": 2.5, "hole_depth": 4, "hole_spacing": 14},
    "test": {"grip_force": 40, "target_force": 50, "repeats": 2},
    "fabrics": {
        "towel": {"friction": 0.40, "thickness": 2.0, "bend_length": 1.0},
        "jeans": {"friction": 0.22, "thickness": 1.0, "bend_length": 3.5},
    },
}


@pytest.fixture
def raw():
    return copy.deepcopy(BASE)


@pytest.fixture(autouse=True)
def decimal_point(monkeypatch):
    """The sheet format follows the system language; tests must not."""
    monkeypatch.setattr("margo_ai.lab._decimal_comma", lambda: False)
