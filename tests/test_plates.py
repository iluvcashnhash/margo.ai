import numpy as np
import pytest

from margo_ai.plates import arrange
from margo_ai.shapes import Mesh


def box(x, y, z=20.0):
    corners = np.array([[i, j, k] for i in (0, x) for j in (0, y) for k in (0, z)], float)
    return Mesh(corners - [x / 2, 0, 0], np.array([[0, 1, 2], [5, 6, 7]]))


def parts(plate):
    """Bounding boxes of the parts, eight corners each."""
    corners = plate.vertices.reshape(-1, 8, 3)
    return np.concatenate([corners.min(axis=1)[:, :2], corners.max(axis=1)[:, :2]], axis=1)


def test_parts_stay_on_the_plate_and_apart():
    plates = arrange([box(30, 9) for _ in range(40)], (100, 120))
    assert len(plates) > 1
    assert sum(len(parts(p)) for p in plates) == 40
    for plate in plates:
        found = parts(plate)
        assert found.min() >= 5 and (found[:, 2:] <= [95, 115]).all()
        for i, a in enumerate(found):
            for b in found[i + 1 :]:
                gap = np.maximum(b[:2] - a[2:], a[:2] - b[2:])
                assert gap.max() >= 5 - 1e-9
        assert plate.triangles.max() == len(plate.vertices) - 1


def test_different_sizes_share_a_plate():
    (plate,) = arrange([box(30, 9), box(50, 12), box(20, 7)], (220, 220))
    assert len(parts(plate)) == 3


def test_too_long_part_is_explained():
    with pytest.raises(ValueError, match="95.0 x 9.0 mm.*100 x 100"):
        arrange([box(95, 9)], (100, 100))
