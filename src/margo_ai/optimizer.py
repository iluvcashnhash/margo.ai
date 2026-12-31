"""Choose the next designs to print.

Each test costs a print and several pulls, so the search is Bayesian: a Gaussian
process predicts the score of untested designs together with its uncertainty, and
the designs with the highest expected improvement are proposed.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .config import DECIMALS, Config

Design = dict[str, float]
_POOL = 2000
_EXPLORE = 0.01  # Smallest improvement worth a print, in standardised score.


class SpaceExhausted(RuntimeError):
    """Every printable design in the ranges has been proposed already."""


def propose(
    config: Config,
    observed: list[tuple[Design, float]],
    pending: list[Design],
    count: int,
    rng: np.random.Generator,
) -> list[Design]:
    """Propose up to `count` new designs.

    `observed` pairs tested designs with scores. `pending` designs are being
    tested; the search assumes they score as predicted and looks elsewhere.
    """
    known = [design for design, _ in observed] + list(pending)
    taken = {_key(config, design) for design in known}
    warm_up = max(6, 2 * (len(config.space) + 1))
    model = _Model(config, observed) if len(observed) >= warm_up else None
    batch: list[Design] = []
    for _ in range(count):
        pool = [d for d in _pool(config, observed, rng) if _key(config, d) not in taken]
        if not pool:
            break
        if model is None:
            chosen = _far_from(config, pool[:30], known + batch)
        else:
            chosen = model.best(pool, list(pending) + batch)
        batch.append(chosen)
        taken.add(_key(config, chosen))
    if not batch:
        raise SpaceExhausted("every printable design in these ranges has been tried")
    return batch


def _key(config: Config, design: Design) -> tuple[float, ...]:
    return tuple(round(design[name], DECIMALS) for name in config.space)


def _unit(config: Config, designs: list[Design]) -> np.ndarray:
    """Scale the searched parameters so that each range becomes 0 to 1."""
    low, high = np.array(list(config.space.values())).T
    rows = np.array([[design[name] for name in config.space] for design in designs])
    return (rows.reshape(-1, len(low)) - low) / (high - low)


def _pool(
    config: Config, observed: list[tuple[Design, float]], rng: np.random.Generator
) -> list[Design]:
    """Random designs plus variations of the best ones found so far."""
    designs = config.sample(_POOL, rng)
    if observed:
        low, high = np.array(list(config.space.values())).T
        leaders = sorted(observed, key=lambda pair: -pair[1])[:3]
        centres = low + _unit(config, [design for design, _ in leaders]) * (high - low)
        steps = rng.normal(0, 0.05, (_POOL // 4, len(low))) * (high - low)
        designs += config.designs(centres[rng.integers(len(centres), size=len(steps))] + steps)
    return designs


def _far_from(config: Config, pool: list[Design], known: list[Design]) -> Design:
    if not known:
        return pool[0]
    gaps = _unit(config, pool)[:, None, :] - _unit(config, known)[None, :, :]
    return pool[int(np.linalg.norm(gaps, axis=2).min(axis=1).argmax())]


class _Model:
    def __init__(self, config: Config, observed: list[tuple[Design, float]]):
        self.config = config
        self.x = _unit(config, [design for design, _ in observed])
        scores = np.array([value for _, value in observed])
        self.y = (scores - scores.mean()) / (scores.std() or 1.0)
        kernel = ConstantKernel(1.0, (0.05, 20)) * Matern(
            length_scale=[0.5] * self.x.shape[1], length_scale_bounds=(0.05, 10), nu=2.5
        ) + WhiteKernel(0.05, (1e-5, 1.0))
        gp = GaussianProcessRegressor(kernel, n_restarts_optimizer=2, random_state=0)
        with warnings.catch_warnings():
            # A length scale at its bound means "this parameter hardly matters".
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.kernel = gp.fit(self.x, self.y).kernel_

    def best(self, pool: list[Design], assumed: list[Design]) -> Design:
        """The design with the highest expected improvement."""
        # Compare with the smoothed best score, not the luckiest noisy one.
        target = self._fit(assumed).predict(self.x).max() + _EXPLORE
        mean, spread = self.predict(pool, assumed)
        z = (mean - target) / spread
        return pool[int((spread * (z * norm.cdf(z) + norm.pdf(z))).argmax())]

    def predict(self, designs: list[Design], assumed: list[Design]) -> tuple:
        """Expected score and its uncertainty, both in standardised units."""
        x = _unit(self.config, designs)
        mean, spread = self._fit(assumed).predict(x, return_std=True)
        # Leave out the noise of a single pull: repeating a test does not improve a design.
        return mean, np.sqrt(np.maximum(spread**2 - self.kernel.k2.noise_level, 1e-12))

    def _fit(self, assumed: list[Design]) -> GaussianProcessRegressor:
        """The model, taking for granted that `assumed` designs score as predicted."""
        gp = GaussianProcessRegressor(self.kernel, optimizer=None).fit(self.x, self.y)
        if not assumed:
            return gp
        extra = _unit(self.config, assumed)
        x, y = np.vstack([self.x, extra]), np.concatenate([self.y, gp.predict(extra)])
        return GaussianProcessRegressor(self.kernel, optimizer=None).fit(x, y)
