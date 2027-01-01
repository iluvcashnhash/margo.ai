"""Lay out a whole batch on the printer's plate, so that it prints in one go."""

from __future__ import annotations

import numpy as np

from .shapes import Mesh

GAP = 5.0  # Between parts and to the edge of the plate, in millimetres.


def arrange(parts: list[Mesh], plate: tuple[float, float]) -> list[Mesh]:
    """Place the parts in rows, in the given order, on as few plates as that takes."""
    plates: list[list[Mesh]] = [[]]
    x = y = GAP
    row = 0.0
    for part in parts:
        corner = part.vertices.min(axis=0)
        width, depth, _ = np.ptp(part.vertices, axis=0)
        if width > plate[0] - 2 * GAP or depth > plate[1] - 2 * GAP:
            raise ValueError(
                f"a fingertip of {width:.1f} x {depth:.1f} mm does not fit the "
                f"{plate[0]:g} x {plate[1]:g} mm plate with {GAP:g} mm around it"
            )
        if x + width > plate[0] - GAP:
            x, y, row = GAP, y + row + GAP, 0.0
        if y + depth > plate[1] - GAP:
            plates.append([])
            x, y, row = GAP, GAP, 0.0
        plates[-1].append(Mesh(part.vertices - corner + [x, y, 0], part.triangles))
        x, row = x + width + GAP, max(row, depth)
    return [_merge(found) for found in plates if found]


def _merge(parts: list[Mesh]) -> Mesh:
    starts = np.cumsum([0, *(len(part.vertices) for part in parts)])
    return Mesh(
        np.concatenate([part.vertices for part in parts]),
        np.concatenate([part.triangles + start for part, start in zip(parts, starts)]),
    )
