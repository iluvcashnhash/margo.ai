import numpy as np
import pytest

from margo_ai import shapes
from margo_ai.config import Config
from margo_ai.optimizer import SpaceExhausted, _Model, propose
from margo_ai.scoring import score
from margo_ai.simulator import expected_force


def truth(config, design):
    pulls = {fabric: [expected_force(config, design, fabric)] for fabric in config.fabrics}
    return score(pulls, config.target_force, config.worst_fabric_weight).total


def search(config, seed, count):
    observed = []
    while len(observed) < count:
        rng = np.random.default_rng([seed, len(observed)])
        for design in propose(config, observed, [], 4, rng):
            observed.append((design, truth(config, design)))
    return observed


def test_proposals_are_printable_distinct_and_repeatable(raw):
    config = Config.from_dict(raw)
    observed = search(config, 0, 16)
    pending = [observed.pop()[0]]
    batch = propose(config, observed, pending, 5, np.random.default_rng(3))
    assert batch == propose(config, observed, pending, 5, np.random.default_rng(3))
    everything = [tuple(d.items()) for d in batch + pending + [d for d, _ in observed]]
    assert len(batch) == 5 and len(set(everything)) == len(everything)
    for design in batch:
        assert shapes.problems(config.template, design, config.mount) == []
        assert all(low <= design[k] <= high for k, (low, high) in config.space.items())


def test_beats_random_search_on_the_simulator(raw):
    config = Config.from_dict(raw)
    wins, count = 0, 28
    for seed in range(6):
        found = max(value for _, value in search(config, seed, count))
        rng = np.random.default_rng(seed)
        blind = max(truth(config, d) for d in config.sample(200, rng)[:count])
        wins += found > blind
    assert wins >= 5


def test_small_space_runs_out_instead_of_repeating(raw):
    raw["shape"]["parameters"].update(depth=1, crest=1, pitch=[4, 4.02])
    config = Config.from_dict(raw)
    batch = propose(config, [], [], 5, np.random.default_rng(0))
    assert sorted(d["pitch"] for d in batch) == [4.0, 4.01, 4.02]
    with pytest.raises(SpaceExhausted):
        propose(config, [(d, 0.5) for d in batch], [], 5, np.random.default_rng(0))


def test_equal_scores_do_not_break_the_model(raw):
    config = Config.from_dict(raw)
    observed = [(d, 0.0) for d in config.sample(60, np.random.default_rng(0))[:12]]
    assert len(propose(config, observed, [], 4, np.random.default_rng(0))) == 4


def test_repeated_measurements_make_the_model_certain(raw):
    """Noise of a single pull must not look like something worth exploring."""
    config = Config.from_dict(raw)
    design = config.sample(20, np.random.default_rng(0))[0]
    rng = np.random.default_rng(1)
    others = config.sample(30, rng)[:12]
    observed = [(d, truth(config, d) + rng.normal(0, 0.05)) for d in others + [design] * 40]
    model = _Model(config, observed)
    _, spread = model.predict([design], [])
    assert spread[0] < 0.5 * np.sqrt(model.kernel.k2.noise_level)
