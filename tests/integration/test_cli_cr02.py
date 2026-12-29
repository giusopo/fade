"""Integration cases IT-04…IT-05 for CR-02 CLI, output and saved config."""

import json
from pathlib import Path

import pandas as pd


def _config(cli_config, output, dataset="tiny.csv"):
    return cli_config.resolve_config(None, {
        "dataset": dataset, "target": "target", "positive_label": 1,
        "seed": 67, "output": str(output), "operators": ["scale_values"],
        "symptoms": ["Gini Index"], "operator_params": None,
        "ignore_features": [],
    })


def _dataset(path):
    path.mkdir()
    pd.DataFrame({"feature": range(1, 11), "group": [0, 1] * 5,
                  "target": [0, 1] * 5}).to_csv(path / "tiny.csv", index=False)


def test_it04_cli_pipeline_export_e_analyze(importa, tmp_path, monkeypatch):
    """IT-04: CLI configuration reaches the pipeline and statistical analysis."""
    data = tmp_path / "data"
    _dataset(data)
    cli = importa("cli")
    cli_config = importa("cli_config")
    monkeypatch.setattr(cli, "DATA_PATH", data)
    output = tmp_path / "custom" / "results"

    cli._run(_config(cli_config, output))
    assert list(output.glob("results_*.csv"))
    cli.main(["analyze", "--output", str(output)])
    assert (output / "results.csv").is_file()
    assert (output / "fade_analysis.csv").is_file()
    assert (output / "symptom_sensitivity_results.csv").is_file()


def test_it05_config_salvata_riproduce_i_risultati(importa, tmp_path, monkeypatch):
    """IT-05: the saved effective JSON can be loaded for a second run."""
    data = tmp_path / "data"
    _dataset(data)
    cli = importa("cli")
    cli_config = importa("cli_config")
    monkeypatch.setattr(cli, "DATA_PATH", data)
    output = tmp_path / "results"

    cli._run(_config(cli_config, output))
    saved_path = next(output.glob("fade_config_*.json"))
    saved = cli_config.load_json(saved_path)
    replay = cli_config.resolve_config(saved, None)
    assert replay.seed == 67
    assert replay.operator_params["scale_values"]["percentage"] == 20
    before = pd.read_csv(next(output.glob("results_*.csv")))
    cli._run(replay)
    result_files = sorted(output.glob("results_*.csv"))
    assert len(result_files) == 2
    after = pd.read_csv(result_files[-1])
    pd.testing.assert_frame_equal(before, after)
