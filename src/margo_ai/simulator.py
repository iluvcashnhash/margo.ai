"""A made-up fabric pull test for trying the loop without hardware.

This is NOT a validated model of fabric grasping. The formulas follow plausible
trends (friction, teeth sinking into cloth, thin teeth bending) and the
coefficients were chosen by hand so that the search has a real trade-off. Use it
to check the software and to rehearse an experiment, never to choose a
fingertip.
"""

from __future__ import annotations

import math

import numpy as np

from .config import Config

NOISE = 0.06  # Relative spread between repeated pulls.


def expected_force(config: Config, design: dict[str, float], fabric: str) -> float:
    """Force in newtons at which the fabric slips, before noise."""
    cloth = config.fabrics[fabric]
    friction, thickness, bend = cloth["friction"], cloth["thickness"], cloth["bend_length"]
    depth, pitch = design["depth"], design["pitch"]
    crest = design.get("crest", pitch / 4)

    # Stiff fabric bridges narrow gaps; thick fabric does not fit into them.
    follows = 1 / (1 + (bend / pitch) ** 2)
    fits = min(1.0, (pitch - crest) / (2 * thickness))
    # Deep thin teeth bend away under load.
    holds_shape = 1 / (1 + (depth / pitch) ** 4 * 16)
    sunk = depth * follows * fits * holds_shape

    teeth = design["length"] / pitch
    if config.template == "waves":
        # Interlocked waves bend the fabric at every crest, like a rope over pulleys.
        turn = 2 * math.atan(math.pi * sunk / pitch)
        gain = friction * turn * 1.2 * math.sqrt(2 * teeth)
    else:
        # Teeth press into the cloth; a narrow crest bites better.
        gain = 0.7 * min(sunk / thickness, 1.5) * math.sqrt(teeth) / (1 + crest)
    return 2 * friction * config.grip_force * (1 + gain)


def simulate_pull(
    config: Config, design: dict[str, float], fabric: str, rng: np.random.Generator
) -> float:
    noise = max(0.0, 1 + NOISE * rng.standard_normal())
    return round(expected_force(config, design, fabric) * noise, 2)
