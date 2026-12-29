"""Unit cases UT-68…UT-73 for the CR-02 command line and seed handling."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def cli(importa):
    return importa("cli")


@pytest.fixture
def cli_config(importa):
    return importa("cli_config")


@pytest.mark.blackbox
def test_ut68_cli_parser_sottocomandi_e_opzioni(cli):
    """UT-68: run and analyze expose the CR-02 command-line interface."""
    args = cli._parser().parse_args([
        "run", "--dataset", "adult.csv", "--target", "income",
        "--positive-label", "1", "--seed", "0", "--output", "out",
        "--operators", "scale_values", "--symptoms", "Gini Index",
        "--operator-params", '{"scale_values": {"percentage": 30}}',
        "--ignore-features", "id",
    ])
    assert args.command == "run"
    assert args.seed == 0
    assert args.operator_params == {"scale_values": {"percentage": 30}}
    assert cli._parser().parse_args(["analyze", "--output", "out"]).command == "analyze"


@pytest.mark.blackbox
def test_ut69_config_precedenza_e_valori_falsy(cli_config):
    """UT-69: explicit CLI values override JSON, including zero and empty lists."""
    config = cli_config.resolve_config(
        {"dataset": "json.csv", "target": "y", "seed": 67,
         "operators": ["scale_values"], "symptoms": ["Gini Index"]},
        {"dataset": "cli.csv", "target": "label", "seed": 0,
         "operators": [], "symptoms": [], "ignore_features": []},
    )
    assert config.dataset == "cli.csv"
    assert config.target == "label"
    assert config.seed == 0
    assert config.operators == []
    assert config.symptoms == []
    assert config.ignore_features == []


@pytest.mark.blackbox
@pytest.mark.parametrize("values, message", [
    ({"dataset": "", "target": "y"}, "dataset"),
    ({"dataset": "x.csv", "target": "", "seed": -1}, "target"),
    ({"dataset": "x.csv", "target": "y", "seed": -1}, "seed"),
    ({"dataset": "x.csv", "target": "y", "operator_params": []}, "operator_params"),
])
def test_ut70_config_valori_non_validi(cli_config, values, message):
    """UT-70: invalid and incomplete JSON configurations fail clearly."""
    with pytest.raises(ValueError, match=message):
        cli_config.resolve_config(values, None)


@pytest.mark.whitebox
def test_ut71_generator_deterministico_e_indipendente(importa):
    """UT-71: logical experiment scopes have stable, independent generators."""
    randomness = importa("randomness")
    first = randomness.generator(67, "operator", "age", "scale_values").integers(0, 2**31, 8)
    same = randomness.generator(67, "operator", "age", "scale_values").integers(0, 2**31, 8)
    other = randomness.generator(67, "operator", "age", "add_noise").integers(0, 2**31, 8)
    different_seed = randomness.generator(68, "operator", "age", "scale_values").integers(0, 2**31, 8)
    assert first.tolist() == same.tolist()
    assert first.tolist() != other.tolist()
    assert first.tolist() != different_seed.tolist()
    assert isinstance(randomness.random_seed(), int)


@pytest.mark.blackbox
def test_ut72_configurazione_effettiva_completa(cli, importa, tmp_path):
    """UT-72: the saved configuration contains effective defaults and seed."""
    pipeline_module = importa("pipeline")
    pipeline = pipeline_module.FadePipeline(
        operators=["scale_values"], symptoms=["Gini Index"], seed=0)
    config = SimpleNamespace(dataset="mini.csv", target="y", positive_label=1)
    path = cli._save_effective_config(config, pipeline, ["id"], tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["seed"] == 0
    assert saved["operators"] == ["scale_values"]
    assert saved["symptoms"] == ["Gini Index"]
    assert saved["operator_params"]["scale_values"]["percentage"] == 20
    assert saved["ignore_features"] == ["id"]
    assert Path(saved["output"]) == tmp_path.resolve()


@pytest.mark.blackbox
def test_ut73_output_path_creato_e_pipeline_esportata(cli, cli_config, monkeypatch, tmp_path):
    """UT-73: a custom output path is created and receives every pipeline export."""
    import pandas as pd

    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"feature": range(1, 11), "group": [0, 1] * 5,
                  "target": [0, 1] * 5}).to_csv(data / "tiny.csv", index=False)
    monkeypatch.setattr(cli, "DATA_PATH", data)
    config = cli_config.resolve_config(None, {
        "dataset": "tiny.csv", "target": "target", "positive_label": 1,
        "seed": 0, "output": str(tmp_path / "nested" / "results"),
        "operators": ["scale_values"], "symptoms": ["Gini Index"],
        "operator_params": None, "ignore_features": [],
    })
    cli._run(config)
    output = Path(config.output)
    assert list(output.glob("results_*.csv"))
    assert list(output.glob("feature_*/*transformed*.csv"))
    assert list(output.glob("fade_config_*.json"))
