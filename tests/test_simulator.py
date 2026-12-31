import numpy as np
import pytest

from margo_ai.config import Config
from margo_ai.simulator import expected_force, simulate_pull


def test_pulls_are_noisy_but_repeatable(raw):
    config = Config.from_dict(raw)
    design = config.sample(20, np.random.default_rng(0))[0]
    pulls = [simulate_pull(config, design, "towel", np.random.default_rng(i)) for i in range(400)]
    assert pulls[0] == simulate_pull(config, design, "towel", np.random.default_rng(0))
    assert len(set(pulls)) > 300
    truth = expected_force(config, design, "towel")
    assert np.mean(pulls) == pytest.approx(truth, rel=0.02)


@pytest.mark.parametrize("template", ["ridges", "waves"])
def test_the_best_design_is_not_simply_a_corner(raw, template):
    """If the extreme value of every range won, there would be nothing to search."""
    raw["shape"]["template"] = template
    if template == "waves":
        del raw["shape"]["parameters"]["crest"]
    config = Config.from_dict(raw)
    designs = config.sample(3000, np.random.default_rng(0))
    forces = np.array([[expected_force(config, d, f) for f in config.fabrics] for d in designs])
    assert np.isfinite(forces).all() and (forces > 0).all()
    best = designs[int(forces.min(axis=1).argmax())]
    assert any(
        low + 0.1 * (high - low) < best[name] < high - 0.1 * (high - low)
        for name, (low, high) in config.space.items()
    )
    assert forces[:, 1].mean() < forces[:, 0].mean()  # Stiff slippery jeans are harder.
