"""Loading, validation and saving of the configuration of a FADE run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PureWindowsPath


@dataclass(frozen=True)
class FadeConfig:
    dataset: str
    target: str
    positive_label: int = 1
    seed: int | None = None
    output: str = "results"
    operators: list | None = None
    symptoms: list | None = None
    operator_params: dict | None = None
    ignore_features: list | None = None


DEFAULTS = {
    "positive_label": 1,
    "seed": None,
    "output": "results",
    "operators": None,
    "symptoms": None,
    "operator_params": None,
    "ignore_features": None,
}
KNOWN_KEYS = {"dataset", "target", *DEFAULTS}


def load_json(path):
    """Load a JSON object and report malformed files with their path."""
    try:
        with Path(path).open(encoding="utf-8") as file:
            value = json.load(file)
    except FileNotFoundError as error:
        raise ValueError(f"Configuration file not found: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON configuration '{path}': {error.msg}") from error
    if not isinstance(value, dict):
        raise ValueError("Configuration root must be a JSON object.")
    return value


def _validate(raw):
    unknown = sorted(set(raw) - KNOWN_KEYS)
    if unknown:
        raise ValueError(f"Unknown configuration field(s): {', '.join(unknown)}")
    for key in ("dataset", "target", "output"):
        if key in raw and (not isinstance(raw[key], str) or not raw[key].strip()):
            raise ValueError(f"'{key}' must be a non-empty string.")
    # The name of the dataset is part of the names of the exported files.
    # PureWindowsPath recognizes both separators on every system.
    if "dataset" in raw and PureWindowsPath(raw["dataset"]).name != raw["dataset"]:
        raise ValueError("'dataset' must be the name of a CSV file in data/, without its path.")
    if "positive_label" in raw and (not isinstance(raw["positive_label"], int)
                                    or isinstance(raw["positive_label"], bool)):
        raise ValueError("'positive_label' must be an integer.")
    if ("seed" in raw and raw["seed"] is not None
            and (not isinstance(raw["seed"], int)
                 or isinstance(raw["seed"], bool) or raw["seed"] < 0)):
        raise ValueError("'seed' must be a non-negative integer.")
    for key in ("operators", "symptoms", "ignore_features"):
        if key in raw and raw[key] is not None:
            if not isinstance(raw[key], list) or not all(isinstance(item, str) and item for item in raw[key]):
                raise ValueError(f"'{key}' must be a list of non-empty strings or null.")
    if ("operator_params" in raw and raw["operator_params"] is not None
            and (not isinstance(raw["operator_params"], dict)
                 or any(not isinstance(value, dict)
                        for value in raw["operator_params"].values()))):
        raise ValueError("'operator_params' must be an object of parameter objects.")


def resolve_config(file_values=None, cli_values=None):
    """Merge defaults, JSON values and explicitly supplied CLI values."""
    values = dict(DEFAULTS)
    if file_values is not None:
        _validate(file_values)
        values.update(file_values)
    if cli_values:
        explicit = {key: value for key, value in cli_values.items() if value is not None}
        _validate(explicit)
        values.update(explicit)
    if not values.get("dataset") or not values.get("target"):
        raise ValueError("'dataset' and 'target' are required (via CLI or configuration file).")
    _validate(values)
    return FadeConfig(**values)


def save_effective_config(config, pipeline, ignored_features, output_path):
    """Save the fully resolved run configuration without affecting CSV analysis."""
    effective = {
        "dataset": config.dataset,
        "target": config.target,
        "positive_label": config.positive_label,
        "seed": pipeline.effective_seed,
        "output": str(output_path.resolve()),
        "operators": [operator.name for operator in pipeline.operators],
        "symptoms": [symptom.name for symptom in pipeline.symptoms],
        "operator_params": {
            operator.name: dict(operator.params) for operator in pipeline.operators
        },
        "ignore_features": list(ignored_features or []),
    }
    dataset_stem = Path(config.dataset).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = output_path / f"fade_config_{dataset_stem}_{timestamp}.json"
    with path.open("w", encoding="utf-8") as config_file:
        json.dump(effective, config_file, indent=2)
        config_file.write("\n")
    print(f"\n✓ Effective configuration saved: {path}")
    return path
