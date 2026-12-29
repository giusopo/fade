"""Loading and validation of FADE command-line configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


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
