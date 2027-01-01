import pytest
import yaml

from margo_ai.config import Config, ConfigError, load_config


def test_splits_fixed_and_searched_parameters(raw):
    config = Config.from_dict(raw)
    assert config.space == {"depth": (0.4, 3.0), "pitch": (1.5, 8.0), "crest": (0.4, 2.0)}
    assert config.fixed["width"] == 20.0
    assert Config.from_dict(config.to_dict()) == config


def test_manual_fabrics_may_be_a_plain_list(raw):
    raw["tester"] = "manual"
    raw["fabrics"] = ["towel", "jeans"]
    assert list(Config.from_dict(raw).fabrics) == ["towel", "jeans"]


def put(path, value):
    def change(raw):
        *parents, last = path.split(".")
        for key in parents:
            raw = raw[key]
        if value is None:
            del raw[last]
        else:
            raw[last] = value

    return change


@pytest.mark.parametrize(
    "change, expected",
    [
        (put("shape.parameters.depht", 1), "depht"),
        (put("shape.parameters.depth", None), "depth"),
        (put("shape.parameters.depth", [3, 1]), "depth"),
        (put("shape.parameters.depth", [1, 2, 3]), "depth"),
        (put("shape.parameters.depth", float("nan")), "depth"),
        (put("shape.parameters.width", True), "width"),
        (put("shape.template", "spikes"), "spikes"),
        (put("fabrics", {}), "fabrics"),
        (put("fabrics", ["a", "a"]), "fabrics"),
        (put("fabrics", [{"denim": {"friction": 0.2}}]), "quotes"),
        (put("fabrics", ["a", None]), "quotes"),
        (put("fabrics.towel", {"friction": 0.4}), "towel"),
        (put("tester", "robot"), "tester"),
        (put("test.repeats", 0), "repeats"),
        (put("test.target_force", -5), "target_force"),
        (put("worst_fabric_weight", 1.5), "worst_fabric_weight"),
        (put("batch_sise", 2), "batch_sise"),
        (put("shape.parameters.depth", [50, 60]), "printable"),
        (put("mount.hole_depth", 9), "hole_depth"),
    ],
)
def test_mistakes_are_named(raw, change, expected):
    change(raw)
    with pytest.raises(ConfigError, match=expected):
        Config.from_dict(raw)


def test_needs_something_to_search(raw):
    raw["shape"]["parameters"].update(depth=1, pitch=4, crest=1)
    with pytest.raises(ConfigError, match="range"):
        Config.from_dict(raw)


def test_load_reports_bad_files(tmp_path, raw):
    path = tmp_path / "experiment.yaml"
    with pytest.raises(ConfigError, match="not found"):
        load_config(path)
    path.write_text("a: [1", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(path)
    path.write_text("name: 2026-13-45", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(path)
    path.write_text(yaml.safe_dump(raw) + "\nseed: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="seed.*twice"):
        load_config(path)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_config(path) == Config.from_dict(raw)


def test_plate_has_a_default_and_is_checked(raw):
    assert Config.from_dict(raw).plate == (220, 220)
    assert Config.from_dict({**raw, "plate": [180, 180]}).plate == (180, 180)
    for bad in (220, [220], [0, 220], ["a", 2]):
        with pytest.raises(ConfigError, match="plate"):
            Config.from_dict({**raw, "plate": bad})
