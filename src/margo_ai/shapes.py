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
from manifold3d import CrossSection, Manifold, OpType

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

    length, base = params["length"], params["base"]
    depth, pitch = params["depth"], params["pitch"]
    if pitch > length / 2:
        found.append("pitch leaves fewer than two teeth on the fingertip")
    if params["edge_radius"] > min(length / 2, base):
        found.append("edge_radius is larger than the fingertip allows")
    if template == "ridges":
        crest = params["crest"]
        if crest < MIN_FEATURE:
            found.append(f"crest is thinner than {MIN_FEATURE} mm")
        if crest > 0.8 * pitch:
            found.append("crest leaves no room between the teeth")
        elif depth / ((pitch - crest) / 2) > MAX_STEEPNESS:
            found.append("teeth are too steep and would snap off")
    elif pitch**2 / (2 * math.pi**2 * depth) < MIN_FEATURE:
        found.append(f"wave crests are too sharp (radius under {MIN_FEATURE} mm)")
    if mount:
        diameter = mount["hole_diameter"]
        if mount["hole_depth"] > base - MIN_WALL:
            found.append(f"hole_depth needs {MIN_WALL} mm of material left in the base")
        if mount["hole_spacing"] + diameter + 2 * MIN_WALL > length:
            found.append("hole_spacing does not fit the fingertip length")
        if mount["hole_spacing"] < diameter + MIN_WALL:
            found.append("hole_spacing makes the holes overlap")
        if diameter + 2 * MIN_WALL > params["width"]:
            found.append("hole_diameter does not fit the fingertip width")
    return found


def surface(template: str, params: dict[str, float], x: np.ndarray, finger: str) -> np.ndarray:
    """Height of the grip face at positions x measured from the middle."""
    base, depth, pitch = params["base"], params["depth"], params["pitch"]
    if template == "waves":
        sign = 1 if finger == "finger_a" else -1
        return base + depth / 2 * (1 + sign * np.cos(2 * np.pi * x / pitch))
    from_crest = np.abs((x + pitch / 2) % pitch - pitch / 2)
    flank = (pitch - params["crest"]) / 2
    return base + depth * (1 - np.clip((from_crest - params["crest"] / 2) / flank, 0, 1))


def _sample_positions(template: str, params: dict[str, float]) -> np.ndarray:
    half = params["length"] / 2
    if template == "waves":
        return np.linspace(-half, half, math.ceil(params["length"] / _STEP) + 1)
    pitch, crest = params["pitch"], params["crest"]
    centres = np.arange(-math.ceil(half / pitch) - 1, math.ceil(half / pitch) + 2) * pitch
    corners = np.concatenate([centres - crest / 2, centres + crest / 2, centres + pitch / 2])
    inside = corners[np.abs(corners) < half - 1e-6]
    return np.unique(np.concatenate([[-half], inside, [half]]))


def build(
    template: str, params: dict[str, float], mount: dict[str, float] | None
) -> dict[str, Mesh]:
    """Build both fingertips of a pair."""
    found = problems(template, params, mount)
    if found:
        raise ValueError("; ".join(found))
    return {finger: _build_one(template, params, mount, finger) for finger in FINGERS}


def _build_one(template, params, mount, finger) -> Mesh:
    half, width = params["length"] / 2, params["width"]
    x = _sample_positions(template, params)
    y = surface(template, params, x, finger)
    outline = np.vstack([[-half, 0], [half, 0], np.column_stack([x, y])[::-1]])
    profile = CrossSection([outline])

    radius = params["edge_radius"]
    if radius > 0:
        # Rounds the two grip-side corners; the mounting face stays square.
        top, inner = params["base"] + params["depth"], half - radius
        rounded = CrossSection.batch_boolean(
            [
                CrossSection.square((2 * half, top - radius + 1)).translate((-half, -1)),
                CrossSection.square((2 * inner, top + 1)).translate((-inner, -1)),
                CrossSection.circle(radius, 48).translate((-inner, top - radius)),
                CrossSection.circle(radius, 48).translate((inner, top - radius)),
            ],
            OpType.Add,
        )
        profile = profile ^ rounded

    solid = Manifold.extrude(profile, width)
    if mount:
        drill = Manifold.cylinder(mount["hole_depth"] + 1, mount["hole_diameter"] / 2, -1, 48)
        drill = drill.rotate((-90, 0, 0)).translate((0, -1, width / 2))
        for side in (-1, 1):
            solid -= drill.translate((side * mount["hole_spacing"] / 2, 0, 0))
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
