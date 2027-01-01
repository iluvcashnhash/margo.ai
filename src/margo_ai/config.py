"""The experiment file: what may change, what is tested and how it is scored."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import shapes

TESTERS = ("simulator", "manual")
FABRIC_PROPERTIES = ("friction", "thickness", "bend_length")
MOUNT_KEYS = ("hole_diameter", "hole_depth", "hole_spacing")
PLATE = (220.0, 220.0)  # A common printer plate.
DECIMALS = 2  # Designs are rounded to 0.01 mm, finer than any FDM printer.


class ConfigError(ValueError):
    """The experiment file has a mistake the user can fix."""


@dataclass(frozen=True)
class Config:
    name: str
    tester: str
    seed: int
    batch_size: int
    worst_fabric_weight: float
    template: str
    fixed: dict[str, float]
    space: dict[str, tuple[float, float]]
    mount: dict[str, float] | None
    grip_force: float
    target_force: float
    repeats: int
    fabrics: dict[str, dict[str, float]]
    # Left out of comparisons: a new printer does not change the experiment.
    plate: tuple[float, float] = field(default=PLATE, compare=False)

    @classmethod
    def from_dict(cls, raw: Any) -> Config:
        raw = _section(
            raw,
            "the experiment",
            required=("name", "tester", "shape", "test", "fabrics"),
            optional=("seed", "batch_size", "worst_fabric_weight", "mount", "plate"),
        )
        name = raw["name"]
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("name must be text")
        tester = raw["tester"]
        if tester not in TESTERS:
            raise ConfigError(f"tester must be one of {', '.join(TESTERS)}, not {tester!r}")
        weight = _number(raw.get("worst_fabric_weight", 0.5), "worst_fabric_weight")
        if not 0 <= weight <= 1:
            raise ConfigError("worst_fabric_weight must be between 0 and 1")

        template, fixed, space = _shape(raw["shape"])
        mount = raw.get("mount")
        if mount is not None:
            mount = _section(mount, "mount", required=MOUNT_KEYS)
            mount = {key: _positive(mount[key], f"mount.{key}") for key in MOUNT_KEYS}
        test = _section(raw["test"], "test", required=("grip_force", "target_force", "repeats"))

        config = cls(
            name=name.strip(),
            tester=tester,
            seed=_whole(raw.get("seed", 0), "seed", minimum=0),
            batch_size=_whole(raw.get("batch_size", 4), "batch_size", minimum=1),
            worst_fabric_weight=weight,
            template=template,
            fixed=fixed,
            space=space,
            mount=mount,
            grip_force=_positive(test["grip_force"], "test.grip_force"),
            target_force=_positive(test["target_force"], "test.target_force"),
            repeats=_whole(test["repeats"], "test.repeats", minimum=1),
            fabrics=_fabrics(raw["fabrics"], tester),
            plate=_plate(raw.get("plate", PLATE)),
        )
        config._check_something_is_printable()
        return config

    def to_dict(self) -> dict[str, Any]:
        parameters: dict[str, Any] = dict(self.fixed)
        parameters.update({key: list(limits) for key, limits in self.space.items()})
        return {
            "name": self.name,
            "tester": self.tester,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "worst_fabric_weight": self.worst_fabric_weight,
            "shape": {"template": self.template, "parameters": parameters},
            "mount": self.mount,
            "test": {
                "grip_force": self.grip_force,
                "target_force": self.target_force,
                "repeats": self.repeats,
            },
            "fabrics": self.fabrics,
            "plate": list(self.plate),
        }

    def sample(self, count: int, rng: np.random.Generator) -> list[dict[str, float]]:
        """Random designs from the ranges. Only the printable ones are returned."""
        low, high = np.array(list(self.space.values())).T
        return self.designs(low + rng.random((count, len(low))) * (high - low))

    def designs(self, points: np.ndarray) -> list[dict[str, float]]:
        """Turn rows of searched values into complete printable designs."""
        low, high = np.array(list(self.space.values())).T
        rows = np.clip(np.round(np.clip(points, low, high), DECIMALS), low, high)
        found = [{**self.fixed, **dict(zip(self.space, row.tolist()))} for row in rows]
        return [d for d in found if not shapes.problems(self.template, d, self.mount)]

    def _check_something_is_printable(self) -> None:
        rng = np.random.default_rng(0)
        if self.sample(2000, rng):
            return
        low, high = np.array(list(self.space.values())).T
        reasons = Counter()
        for row in low + rng.random((200, len(low))) * (high - low):
            design = {**self.fixed, **dict(zip(self.space, row.tolist()))}
            reasons.update(shapes.problems(self.template, design, self.mount))
        why = "; ".join(reason for reason, _ in reasons.most_common(3))
        raise ConfigError(f"these ranges contain no printable shape: {why}")


def load_config(path: Path) -> Config:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"{path} not found") from None
    except UnicodeDecodeError:
        raise ConfigError(f"{path} is not UTF-8 text") from None
    try:
        raw = yaml.load(text, Loader=_StrictLoader)
    except ConfigError:
        raise
    except (yaml.YAMLError, ValueError) as error:  # ValueError: a date like 2026-13-45.
        raise ConfigError(f"{path} is not valid YAML: {error}") from None
    return Config.from_dict(raw)


class _StrictLoader(yaml.SafeLoader):
    """Plain YAML silently keeps the last of two equal keys; that hides mistakes."""


def _mapping(loader: _StrictLoader, node: yaml.MappingNode) -> dict:
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        if not isinstance(key, (str, int, float, bool)):
            raise ConfigError(f"line {key_node.start_mark.line + 1}: unexpected key")
        if key in seen:
            raise ConfigError(f"{key} is given twice (line {key_node.start_mark.line + 1})")
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=True)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _section(raw: Any, where: str, required: tuple, optional: tuple = ()) -> dict:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a list of 'key: value' lines")
    unknown = [str(key) for key in raw if key not in required + optional]
    if unknown:
        raise ConfigError(
            f"unknown setting in {where}: {', '.join(unknown)} "
            f"(expected {', '.join(required + optional)})"
        )
    missing = [key for key in required if key not in raw]
    if missing:
        raise ConfigError(f"{where} lacks {', '.join(missing)}")
    return raw


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{where} must be a number, not {value!r}")
    return float(value)


def _positive(value: Any, where: str) -> float:
    number = _number(value, where)
    if number <= 0:
        raise ConfigError(f"{where} must be greater than zero")
    return number


def _whole(value: Any, where: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{where} must be a whole number of at least {minimum}, not {value!r}")
    return value


def _shape(raw: Any) -> tuple[str, dict[str, float], dict[str, tuple[float, float]]]:
    raw = _section(raw, "shape", required=("template", "parameters"))
    template = raw["template"]
    if not isinstance(template, str) or template not in shapes.TEMPLATES:
        known = ", ".join(shapes.TEMPLATES)
        raise ConfigError(f"shape.template must be one of {known}, not {template!r}")
    names = shapes.TEMPLATES[template]
    values = _section(raw["parameters"], f"the parameters of {template}", required=names)
    fixed, space = {}, {}
    for name in names:
        value = values[name]
        if isinstance(value, list):
            if len(value) != 2:
                raise ConfigError(f"{name} must be one number or a range [low, high]")
            low, high = (_number(limit, name) for limit in value)
            if low >= high:
                raise ConfigError(f"{name}: the low end of the range must be below the high end")
            space[name] = (low, high)
        else:
            fixed[name] = _number(value, name)
    if not space:
        raise ConfigError("give at least one shape parameter a range [low, high] to search")
    return template, fixed, space


def _plate(raw: Any) -> tuple[float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ConfigError("plate must be the two sides of the printer plate, like [220, 220]")
    return _positive(raw[0], "plate"), _positive(raw[1], "plate")


def _fabrics(raw: Any, tester: str) -> dict[str, dict[str, float]]:
    if isinstance(raw, list):
        for name in raw:
            if not isinstance(name, str):
                raise ConfigError(f"fabrics: {name!r} is not a name; put it in quotes")
        names = [name.strip() for name in raw]
        if len(set(names)) != len(names):
            raise ConfigError("fabrics lists the same name twice")
        raw = dict.fromkeys(names)
    if not isinstance(raw, dict) or not raw:
        raise ConfigError("fabrics must name at least one fabric")
    fabrics = {}
    for name, given in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"fabrics: {name!r} is not a name; put it in quotes")
        needed = FABRIC_PROPERTIES if tester == "simulator" else ()
        where = f"fabric {name}"
        given = _section(given or {}, where, needed, FABRIC_PROPERTIES)
        fabrics[name.strip()] = {
            key: _positive(value, f"{where}: {key}") for key, value in given.items()
        }
    if len(fabrics) != len(raw):
        raise ConfigError("fabrics lists the same name twice")
    return fabrics
