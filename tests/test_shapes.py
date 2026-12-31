from collections import Counter

import numpy as np
import pytest

from margo_ai import shapes

MOUNT = {"hole_diameter": 2.5, "hole_depth": 4.0, "hole_spacing": 14.0}
COMMON = {
    "width": 20.0,
    "length": 30.0,
    "base": 6.0,
    "edge_radius": 1.0,
    "depth": 1.5,
    "pitch": 5.0,
}
PARAMS = {"ridges": {**COMMON, "crest": 1.0}, "waves": COMMON}


def volume(mesh):
    a, b, c = (mesh.vertices[mesh.triangles[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


@pytest.mark.parametrize("template", ["ridges", "waves"])
@pytest.mark.parametrize("mount", [MOUNT, None])
def test_meshes_are_closed_and_the_right_size(template, mount):
    for mesh in shapes.build(template, PARAMS[template], mount).values():
        edges = Counter()
        for a, b, c in mesh.triangles.tolist():
            edges.update([(a, b), (b, c), (c, a)])
        assert all(n == 1 and edges[(b, a)] == 1 for (a, b), n in edges.items())
        size = np.ptp(mesh.vertices, axis=0)
        # Standing on its side, as it should be printed: width is the height.
        assert size == pytest.approx([30.0, 7.5, 20.0], abs=0.05)
        assert mesh.vertices[:, 2].min() == pytest.approx(0)
        assert 30 * 6 * 20 * 0.9 < volume(mesh) < 30 * 7.5 * 20


@pytest.mark.parametrize("template", ["ridges", "waves"])
def test_holes_remove_the_expected_volume(template):
    solid = shapes.build(template, PARAMS[template], None)["finger_a"]
    drilled = shapes.build(template, PARAMS[template], MOUNT)["finger_a"]
    assert volume(solid) - volume(drilled) == pytest.approx(2 * np.pi * 1.25**2 * 4, rel=0.03)


def test_wave_fingers_fit_into_each_other():
    x = np.linspace(-14, 14, 501)
    a = shapes.surface("waves", PARAMS["waves"], x, "finger_a")
    b = shapes.surface("waves", PARAMS["waves"], x, "finger_b")
    assert a + b == pytest.approx(np.full_like(x, 2 * 6 + 1.5))


@pytest.mark.parametrize(
    "template, change, word",
    [
        ("ridges", {"crest": 0.2}, "crest"),
        ("ridges", {"crest": 4.8}, "crest"),
        ("ridges", {"depth": 20.0}, "steep"),
        ("waves", {"depth": 9.0, "pitch": 2.0}, "sharp"),
        ("waves", {"pitch": 25.0}, "pitch"),
        ("waves", {"base": 4.5}, "hole_depth"),
        ("waves", {"length": 17.0}, "hole_spacing"),
        ("waves", {"edge_radius": 9.0}, "edge_radius"),
        ("waves", {"depth": 0.0}, "depth"),
    ],
)
def test_unprintable_shapes_are_explained(template, change, word):
    assert shapes.problems(template, PARAMS[template], MOUNT) == []
    assert word in " ".join(shapes.problems(template, {**PARAMS[template], **change}, MOUNT))


def test_stl_is_valid_binary(tmp_path):
    mesh = shapes.build("waves", PARAMS["waves"], MOUNT)["finger_a"]
    path = tmp_path / "a.stl"
    shapes.write_stl(mesh, path)
    data = path.read_bytes()
    assert int.from_bytes(data[80:84], "little") == len(mesh.triangles)
    assert len(data) == 84 + 50 * len(mesh.triangles)
    first = np.frombuffer(data, dtype="<f4", count=12, offset=84).reshape(4, 3)
    assert first[1:] == pytest.approx(mesh.vertices[mesh.triangles[0]], abs=1e-4)
    assert np.linalg.norm(first[0]) == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("template", ["ridges", "waves"])
@pytest.mark.parametrize("pitch", [5.0, 6.0, 7.3, 10.0])
def test_both_ends_are_rounded_wherever_the_teeth_fall(template, pitch):
    params = {**PARAMS[template], "pitch": pitch}
    for finger, mesh in shapes.build(template, params, MOUNT).items():
        sharp = shapes.surface(
            template, {**params, "edge_radius": 0.0}, np.array([-15.0, 15.0]), finger
        )
        for end, height in zip((-15, 15), sharp):
            face = mesh.vertices[np.abs(mesh.vertices[:, 0] - end) < 1e-3]
            assert face[:, 1].max() == pytest.approx(height - 1.0, abs=0.02)


@pytest.mark.parametrize(
    "template, change, word",
    [
        ("ridges", {"length": 18.5, "edge_radius": 4.0}, "hole_depth"),
        ("ridges", {"base": 0.05, "edge_radius": 0.0}, "base"),
        ("ridges", {"width": 0.1}, "width"),
        ("ridges", {"depth": 0.01}, "depth"),
        ("waves", {"pitch": 0.3, "depth": 0.1}, "pitch"),
        ("waves", {"pitch": 15.0, "depth": 28.0}, "steep"),
    ],
)
def test_fragile_shapes_are_refused(template, change, word):
    mount = MOUNT if word == "hole_depth" else None
    assert word in " ".join(shapes.problems(template, {**PARAMS[template], **change}, mount))
