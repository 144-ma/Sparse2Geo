"""Configuration, portable paths and output helpers."""
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
import json
import sys
import pandas as pd


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def resource(name):
    return Path(str(files("sparse2geo_stage2").joinpath("resources", name)))


def config(value):
    path = resource(value + ".json") if value in ("betaseg", "urocell") else Path(value)
    cfg = read_json(path)
    if cfg["input_mode"] != "raw_local_sdf" or cfg["use_class_id"]:
        raise ValueError("Only the final Raw + local SDF configuration is supported")
    for key in ("input_shape", "core_shape"):
        if len(cfg[key]) != 3 or any(v <= 0 or v % 2 for v in cfg[key]):
            raise ValueError("Shapes must contain three positive even dimensions")
    if (
        any(a > b for a, b in zip(cfg["core_shape"], cfg["input_shape"]))
        or cfg["sdf_clip"] <= 0
    ):
        raise ValueError("Invalid core shape or SDF clip")
    if cfg["test_volume_id"] in cfg["development_volume_ids"]:
        raise ValueError("Development and test volume IDs overlap")
    return cfg


def volume_spec(path):
    path = Path(path).resolve()
    frame = pd.read_csv(path, keep_default_na=False)
    required = {"volume_id", "raw_path", "prediction_path", "gt_path"}
    if required - set(frame) or frame.volume_id.duplicated().any():
        raise ValueError(
            "Volume specification has missing fields or duplicate volume IDs"
        )
    for col in ("raw_path", "prediction_path", "gt_path"):
        frame[col] = frame[col].map(
            lambda x: str((path.parent / str(x)).resolve()) if str(x).strip() else ""
        )
    return frame


@contextmanager
def fresh_output(path):
    final = Path(path).resolve()
    building = final.with_name(final.name + ".building")
    if final.exists() or building.exists():
        raise FileExistsError(f"Refusing to overwrite {final} or {building}")
    building.mkdir(parents=True)
    yield building, final
    building.rename(final)


@contextmanager
def argv(arguments):
    previous = sys.argv
    sys.argv = ["sparse2geo-stage2"] + [str(a) for a in arguments]
    try:
        yield
    finally:
        sys.argv = previous
