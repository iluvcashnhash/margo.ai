"""Fingertip shapes: parameters in millimetres in, closed meshes out.

Every fingertip is one side profile extruded along the finger width. The mesh
stands on its side, so a printer draws the whole grip profile in every layer
and needs no supports.

Axes: x runs along the fingertip, y from the mounting face to the grip face,
z along the width.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold

from . import lettering

COMMON = ("width", "length", "base", "edge_radius", "depth", "pitch")
TEMPLATES: dict[str, tuple[str, ...]] = {
    # Straight teeth with a flat crest. Both fingers are identical.
    "ridges": (*COMMON, "crest"),
    # Smooth waves. The second finger is shifted so that the two interlock.
    "waves": COMMON,
}
FINGERS = ("finger_a", "finger_b")

MIN_FEATURE = 0.4  # One line of a common 0.4 mm nozzle.
MAX_STEEPNESS = 3.0  # Tooth height over flank width; steeper teeth snap off.
MIN_WALL = 1.0
MIN_DEPTH = 0.1
ENGRAVING = 0.6  # Depth of the number on the side.
MAX_LABEL = 6.0
_STEP = 0.1  # Sampling distance along the wave.


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    triangles: np.ndarray


def problems(template: str, params: dict[str, float], mount: dict[str, float] | None) -> list[str]:
    """Explain why a shape cannot be printed or mounted. Empty means it can."""
    found = []
    for name in TEMPLATES[template]:
        if params[name] < 0 or (params[name] == 0 and name != "edge_radius"):
            found.append(f"{name} must be positive")
    if found:
        return found

    length, width, base = params["length"], params["width"], params["base"]
    depth, pitch, radius = params["depth"], params["pitch"], params["edge_radius"]
    for name, value in (("base", base), ("width", width)):
        if value < MIN_WALL:
            found.append(f"{name} is thinner than {MIN_WALL} mm")
    if depth < MIN_DEPTH:
        found.append(f"depth is under {MIN_DEPTH} mm and would vanish in print")
    if pitch < 2 * MIN_FEATURE:
        found.append(f"pitch is under {2 * MIN_FEATURE} mm, too fine to print")
    if pitch > length / 2:
        found.append("pitch leaves fewer than two teeth on the fingertip")
    if radius > 0 and radius > min(length / 2, base - MIN_WALL):
        found.append(f"edge_radius leaves less than {MIN_WALL} mm at the ends")
    if template == "ridges":
        crest = params["crest"]
        if crest < MIN_FEATURE:
            found.append(f"crest is thinner than {MIN_FEATURE} mm")
        if crest > 0.8 * pitch:
            found.append("crest leaves no room between the teeth")
        elif depth / ((pitch - crest) / 2) > MAX_STEEPNESS:
            found.append("teeth are too steep and would snap off")
    else:
        if pitch**2 / (2 * math.pi**2 * depth) < MIN_FEATURE:
            found.append(f"wave crests are too sharp (radius under {MIN_FEATURE} mm)")
        if math.pi * depth / pitch > MAX_STEEPNESS:
            found.append("waves are too steep and would snap off")
    if found or not mount:
        return found

    diameter, spacing = mount["hole_diameter"], mount["hole_spacing"]
    if spacing < diameter + MIN_WALL:
        found.append("hole_spacing makes the holes overlap")
    if diameter + 2 * MIN_WALL > width:
        found.append("hole_diameter does not fit the fingertip width")
    # Distance from the fingertip end to the outer wall of the hole.
    margin = (length - spacing - diameter) / 2 - MIN_WALL
    if margin < 0:
        found.append("hole_spacing does not fit the fingertip length")
    elif mount["hole_depth"] > base - _rounding(np.array(margin), radius) - MIN_WALL:
        found.append(f"hole_depth leaves less than {MIN_WALL} mm of material above the hole")
    return found


def _rounding(from_end: np.ndarray, radius: float) -> np.ndarray:
    """How much a rounded end lowers the grip face at a distance from that end."""
    inside = np.clip(radius - from_end, 0, radius)
    return radius - np.sqrt(radius**2 - inside**2)


def surface(template: str, params: dict[str, float], x: np.ndarray, finger: str) -> np.ndarray:
    """Height of the grip face at positions x measured from the middle."""
    base, depth, pitch = params["base"], params["depth"], params["pitch"]
    if template == "waves":
        sign = 1 if finger == "finger_a" else -1
        teeth = depth / 2 * (1 + sign * np.cos(2 * np.pi * x / pitch))
    else:
        from_crest = np.abs((x + pitch / 2) % pitch - pitch / 2)
        flank = (pitch - params["crest"]) / 2
        teeth = depth * (1 - np.clip((from_crest - params["crest"] / 2) / flank, 0, 1))
    from_end = params["length"] / 2 - np.abs(x)
    return base + teeth - _rounding(from_end, params["edge_radius"])


def _sample_positions(template: str, params: dict[str, float]) -> np.ndarray:
    half, pitch = params["length"] / 2, params["pitch"]
    if template == "waves":
        points = np.linspace(-half, half, math.ceil(params["length"] / _STEP) + 1)
    else:
        crest = params["crest"]
        count = math.ceil(half / pitch) + 1
        centres = np.arange(-count, count + 1) * pitch
        points = np.concatenate([centres - crest / 2, centres + crest / 2, centres + pitch / 2])
    # Equal angles along the arc keep the rounded ends smooth.
    arc = params["edge_radius"] * (1 - np.cos(np.linspace(0, np.pi / 2, 17)))
    points = np.concatenate([points, -half + arc, half - arc])
    points = np.unique(np.round(points[np.abs(points) < half - 1e-3], 4))
    return np.concatenate([[-half], points, [half]])


def _label_height(params: dict[str, float], text: str) -> float:
    """Height of the number engraved beside the teeth, or 0 where it would be unreadable."""
    height = min(params["base"] - 2 * 0.8, MAX_LABEL)
    room = params["length"] - 2 * max(params["edge_radius"], 1.0)
    height *= min(1, room / lettering.width(text, height)) if height > 0 else 1
    return height if lettering.stroke(max(height, 0)) >= MIN_FEATURE else 0


def label_fits(params: dict[str, float], number: int) -> bool:
    return _label_height(params, f"{number}A") > 0


def build(
    template: str,
    params: dict[str, float],
    mount: dict[str, float] | None,
    number: int | None = None,
) -> dict[str, Mesh]:
    """Build both fingertips of a pair, marked like 17A and 17B if there is a number."""
    found = problems(template, params, mount)
    if found:
        raise ValueError("; ".join(found))
    return {
        finger: _build_one(
            template, params, mount, finger, "" if number is None else f"{number}{letter}"
        )
        for finger, letter in zip(FINGERS, "AB")
    }


def _build_one(template, params, mount, finger, text) -> Mesh:
    half, width = params["length"] / 2, params["width"]
    x = _sample_positions(template, params)
    y = surface(template, params, x, finger)
    outline = np.vstack([[-half, 0], [half, 0], np.column_stack([x, y])[::-1]])
    profile = CrossSection([outline])

    solid = Manifold.extrude(profile, width)
    if mount:
        drill = Manifold.cylinder(mount["hole_depth"] + 1, mount["hole_diameter"] / 2, -1, 48)
        drill = drill.rotate((-90, 0, 0)).translate((0, -1, width / 2))
        for side in (-1, 1):
            solid -= drill.translate((side * mount["hole_spacing"] / 2, 0, 0))
    height = _label_height(params, text) if text else 0
    if height:
        # Into the side that faces up in print, at most halfway to a screw hole.
        wall = (width - (mount["hole_diameter"] if mount else 0)) / 2
        depth = min(ENGRAVING, wall / 2)
        letters = lettering.outline(text, height).translate((0, params["base"] / 2))
        solid -= Manifold.extrude(letters, depth + 1).translate((0, 0, width - depth))
    mesh = solid.to_mesh()
    return Mesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts, dtype=np.int64))


def write_stl(mesh: Mesh, path: Path) -> None:
    """Write a binary STL file in millimetres."""
    corners = mesh.vertices[mesh.triangles].astype("<f4")
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    facets = np.zeros(
        len(corners), dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")]
    )
    facets["normal"], facets["corners"] = normals, corners
    header = b"margo.ai fingertip, millimetres".ljust(80, b" ")
    path.write_bytes(header + len(corners).to_bytes(4, "little") + facets.tobytes())
