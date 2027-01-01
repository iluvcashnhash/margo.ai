"""Digits and the letters A and B drawn with strokes, for engraving into a print."""

from __future__ import annotations

from manifold3d import CrossSection, OpType

# Strokes on a grid one unit wide and two units high.
_BOX = [(0, 0), (1, 0), (1, 2), (0, 2), (0, 0)]
_GLYPHS: dict[str, list[list[tuple[float, float]]]] = {
    "0": [_BOX],
    "1": [[(0.1, 1.5), (0.6, 2), (0.6, 0)]],
    "2": [[(0, 2), (1, 2), (1, 1), (0, 1), (0, 0), (1, 0)]],
    "3": [[(0, 2), (1, 2), (1, 0), (0, 0)], [(0.3, 1), (1, 1)]],
    "4": [[(0, 2), (0, 1), (1, 1)], [(1, 2), (1, 0)]],
    "5": [[(1, 2), (0, 2), (0, 1), (1, 1), (1, 0), (0, 0)]],
    "6": [[(1, 2), (0, 2), (0, 0), (1, 0), (1, 1), (0, 1)]],
    "7": [[(0, 2), (1, 2), (0.4, 0)]],
    "8": [_BOX, [(0, 1), (1, 1)]],
    "9": [[(1, 1), (0, 1), (0, 2), (1, 2), (1, 0), (0, 0)]],
    "A": [[(0, 0), (0.5, 2), (1, 0)], [(0.2, 0.7), (0.8, 0.7)]],
    "B": [
        [(0, 0), (0, 2), (0.7, 2), (0.95, 1.75), (0.95, 1.25), (0.7, 1), (0, 1)],
        [(0.7, 1), (1, 0.7), (1, 0.3), (0.7, 0), (0, 0)],
    ],
}
_STROKE = 0.36  # In the same units.
_ADVANCE = 1.8
_LAST_GAP = 0.5  # Extra space before the letter, so that B is not taken for an 8.


def width(text: str, height: float) -> float:
    """Width of the text when its digits are `height` tall."""
    return ((len(text) - 1) * _ADVANCE + _LAST_GAP + 1 + _STROKE) * height / (2 + _STROKE)


def stroke(height: float) -> float:
    return _STROKE * height / (2 + _STROKE)


def outline(text: str, height: float) -> CrossSection:
    """The text centred on the origin."""
    found = []
    for index, sign in enumerate(text):
        left = index * _ADVANCE + (_LAST_GAP if index == len(text) - 1 else 0)
        for line in _GLYPHS[sign]:
            dots = [
                CrossSection.square((_STROKE, _STROKE), True).translate((left + x, y))
                for x, y in line
            ]
            found += [CrossSection.batch_hull(pair) for pair in zip(dots, dots[1:])]
    scale = height / (2 + _STROKE)
    middle = ((len(text) - 1) * _ADVANCE + _LAST_GAP + 1) / 2
    shape = CrossSection.batch_boolean(found, OpType.Add)
    return shape.translate((-middle, -1)).scale((scale, scale))
