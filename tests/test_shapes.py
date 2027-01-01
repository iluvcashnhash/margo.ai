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


# Engraved numbers


def closed(mesh):
    edges = Counter()
    for a, b, c in mesh.triangles.tolist():
        edges.update([(a, b), (b, c), (c, a)])
    return all(n == 1 and edges[(b, a)] == 1 for (a, b), n in edges.items())


@pytest.mark.parametrize("template", ["ridges", "waves"])
@pytest.mark.parametrize("number", [1, 380, 2467, 9850])
def test_number_is_engraved_into_the_upper_side(template, number):
    plain = shapes.build(template, PARAMS[template], MOUNT)
    marked = shapes.build(template, PARAMS[template], MOUNT, number)
    for finger in shapes.FINGERS:
        assert closed(marked[finger])
        cut = volume(plain[finger]) - volume(marked[finger])
        assert 1 < cut < 60
        assert np.ptp(marked[finger].vertices, axis=0) == pytest.approx(
            np.ptp(plain[finger].vertices, axis=0)
        )
        floor = marked[finger].vertices[
            np.isclose(marked[finger].vertices[:, 2], 20 - shapes.ENGRAVING)
        ]
        # Away from the edges, and below the teeth, so that the grip face is untouched.
        assert floor[:, 1].min() > 0.5 and floor[:, 1].max() < 5.5
        assert np.abs(floor[:, 0]).max() < 14
    assert volume(marked["finger_a"]) != volume(marked["finger_b"])


def test_no_number_where_it_would_be_unreadable():
    thin = {**PARAMS["waves"], "base": 2.0}
    assert not shapes.label_fits(thin, 7)
    assert shapes.label_fits(PARAMS["waves"], 7)
    plain, marked = (shapes.build("waves", thin, None, n)["finger_a"] for n in (None, 7))
    assert volume(plain) == volume(marked)


def test_number_leaves_a_wall_above_the_screw_hole():
    narrow = {**PARAMS["waves"], "width": 4.5}
    mesh = shapes.build("waves", narrow, MOUNT, 88)["finger_b"]
    assert closed(mesh)
    below = mesh.vertices[:, 2][mesh.vertices[:, 2] < 4.5 - 1e-6].max()
    assert below - (2.25 + 1.25) >= 0.5 - 1e-6


def engraved(mesh, points):
    """Which of the points (x, y) lie in the floor of the engraving."""
    a, b, c = (mesh.vertices[mesh.triangles[:, i]] for i in range(3))
    floor = np.isclose(np.stack([a, b, c])[:, :, 2], 20 - shapes.ENGRAVING).all(axis=0)
    a, b, c = (corner[floor][:, :2] for corner in (a, b, c))

    def side(p, q, point):
        return (q - p)[:, 0] * (point - p)[:, 1] - (q - p)[:, 1] * (point - p)[:, 0]

    found = []
    for point in points:
        sides = np.stack([side(a, b, point), side(b, c, point), side(c, a, point)])
        found.append(bool((sides >= 0).all(axis=0).any() or (sides <= 0).all(axis=0).any()))
    return found


# Strokes of a seven-segment display: top, upper left, upper right, middle, lower left,
# lower right, bottom.
SEGMENTS = {
    "0": "1110111",
    "2": "1011101",
    "3": "1011011",
    "4": "0111010",
    "5": "1101011",
    "6": "1101111",
    "8": "1111111",
    "9": "1111011",
}


@pytest.mark.parametrize("digit", SEGMENTS)
def test_digits_read_correctly_from_above(digit):
    # Seen from above with the grip face up, x runs to the right.
    number = int("1" + digit)  # 10, 12, ... so that zero is not lost.
    mesh = shapes.build("waves", PARAMS["waves"], MOUNT, number)["finger_a"]
    height = 6 - 1.6
    unit = height / 2.36
    # Text like 12A: 1, digit, letter at 0, 1.8 and 4.1 units; 5.1 units wide.
    left = (1.8 - 5.1 / 2) * unit
    # Slightly off the centre lines, where triangles of the mesh meet.
    spots = [(0.47, 2), (0, 1.47), (1, 1.47), (0.47, 1.03), (0, 0.47), (1, 0.47), (0.47, 0)]
    points = [np.array([left + x * unit, 3 + (y - 1) * unit]) for x, y in spots]
    assert "".join(str(int(hit)) for hit in engraved(mesh, points)) == SEGMENTS[digit]
