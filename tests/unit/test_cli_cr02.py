"""Unit cases UT-68…UT-79 and UT-82…UT-85 for the CR-02 command line and seed handling."""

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
def test_ut72_configurazione_effettiva_completa(cli_config, importa, tmp_path):
    """UT-72: the saved configuration contains effective defaults and seed."""
    pipeline_module = importa("pipeline")
    pipeline = pipeline_module.FadePipeline(
        operators=["scale_values"], symptoms=["Gini Index"], seed=0)
    config = SimpleNamespace(dataset="mini.csv", target="y", positive_label=1)
    path = cli_config.save_effective_config(config, pipeline, ["id"], tmp_path)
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


@pytest.mark.blackbox
@pytest.mark.parametrize("content, message", [
    ("{", "Invalid JSON configuration"),
    ("[]", "Configuration root must be a JSON object"),
])
def test_ut74_caricamento_json_non_valido(cli_config, tmp_path, content, message):
    """UT-74: malformed and non-object JSON files report clear errors."""
    path = tmp_path / "config.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        cli_config.load_json(path)
    with pytest.raises(ValueError, match="Configuration file not found"):
        cli_config.load_json(tmp_path / "missing.json")


@pytest.mark.blackbox
@pytest.mark.parametrize("values, message", [
    ({"dataset": "x.csv", "target": "y", "extra": 1}, "Unknown configuration"),
    ({"dataset": "x.csv", "target": "y", "positive_label": True}, "positive_label"),
    ({"dataset": "x.csv", "target": "y", "seed": True}, "seed"),
    ({"dataset": "x.csv", "target": "y", "operators": [1]}, "operators"),
    ({"dataset": "x.csv", "target": "y", "operator_params": {"x": []}}, "operator_params"),
])
def test_ut75_validazione_json_campi_non_validi(cli_config, values, message):
    """UT-75: every supported field rejects incompatible values."""
    with pytest.raises(ValueError, match=message):
        cli_config.resolve_config(values)


@pytest.mark.blackbox
def test_ut76_configurazione_incompleta_e_json_argument(cli, cli_config):
    """UT-76: missing required fields and malformed operator JSON are rejected."""
    with pytest.raises(ValueError, match="dataset.*target"):
        cli_config.resolve_config({"dataset": "x.csv"})
    with pytest.raises(Exception, match="invalid JSON object"):
        cli._json_argument("{")
    with pytest.raises(Exception, match="must be a JSON object"):
        cli._json_argument("[]")


@pytest.mark.blackbox
def test_ut77_run_errori_target_operatori_sintomi(cli, cli_config, monkeypatch, tmp_path):
    """UT-77: run validates target and explicit empty component selections."""
    import pandas as pd

    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"feature": [1, 2], "target": [0, 1]}).to_csv(data / "tiny.csv", index=False)
    monkeypatch.setattr(cli, "DATA_PATH", data)
    base = {"dataset": "tiny.csv", "target": "target", "positive_label": 1,
            "seed": 0, "output": str(tmp_path / "out"), "operator_params": None,
            "ignore_features": []}
    with pytest.raises(ValueError, match="target attribute"):
        cli._run(cli_config.resolve_config({**base, "target": "missing"}))
    with pytest.raises(ValueError, match="mutation operator"):
        cli._run(cli_config.resolve_config({**base, "operators": [], "symptoms": ["Gini Index"]}))
    with pytest.raises(ValueError, match="symptom"):
        cli._run(cli_config.resolve_config({**base, "operators": ["scale_values"], "symptoms": []}))


@pytest.mark.blackbox
def test_ut78_main_errori_analyze_e_interattivo(cli, monkeypatch, tmp_path):
    """UT-78: analyze rejects invalid paths and no-subcommand delegates interactively."""
    monkeypatch.setattr(cli, "_interactive", lambda: 23)
    assert cli.main([]) == 23
    with pytest.raises(SystemExit):
        cli.main(["analyze", "--output", str(tmp_path / "missing")])
    file_path = tmp_path / "not-a-directory"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["analyze", "--output", str(file_path)])


@pytest.mark.blackbox
def test_ut79_export_risultati_vuoti_e_none(importa, tmp_path, capsys):
    """UT-79: result export skips empty and non-computable symptoms safely."""
    export = importa("utils.result_handlers").export_streamlined_results
    assert export([], "tiny.csv", tmp_path) is None
    result = {
        "mutation_source_feature": "x", "dataset": "tiny.csv",
        "mutation_source_feature_type": "numeric", "mutation_type": "scale_values",
        "sensitive_attr_analyzed": "x", "pre_Gini Index": None,
        "post_Gini Index": None,
    }
    assert export([result], "tiny.csv", tmp_path) is None
    assert "No results to export" in capsys.readouterr().out


@pytest.mark.blackbox
def test_ut82_nessun_esperimento_o_risultato_e_un_errore(cli, monkeypatch, tmp_path, capsys):
    """UT-82: run and analyze exit with an error when they produce nothing."""
    import pandas as pd

    data, output = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    pd.DataFrame({"feature": range(10), "target": [0, 1] * 5}).to_csv(data / "tiny.csv", index=False)
    monkeypatch.setattr(cli, "DATA_PATH", data)

    # category_flip does not support the only feature, which is numeric.
    with pytest.raises(SystemExit) as run:
        cli.main(["run", "--dataset", "tiny.csv", "--target", "target", "--seed", "0",
                  "--operators", "category_flip", "--output", str(output)])
    assert run.value.code == 2
    assert "No experiment was completed" in capsys.readouterr().err
    assert not list(output.iterdir())

    with pytest.raises(SystemExit) as analyze:
        cli.main(["analyze", "--output", str(output)])
    assert analyze.value.code == 2
    assert "No results to analyze" in capsys.readouterr().err


@pytest.mark.blackbox
@pytest.mark.parametrize("dataset", ["sub/tiny.csv", "sub\\tiny.csv", "/tmp/tiny.csv", "C:\\data\\tiny.csv"])
def test_ut83_dataset_con_percorso(cli_config, dataset):
    """UT-83: a path is rejected before the experiments, not at the export."""
    with pytest.raises(ValueError, match="without its path"):
        cli_config.resolve_config({"dataset": dataset, "target": "y"})


@pytest.mark.whitebox
def test_ut84_pyproject_moduli_e_versione_di_python():
    """UT-84: the package declares every top-level module of src/ and the
    Python version of requirements-lock.txt."""
    import tomllib

    root = Path(__file__).resolve().parents[2]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    modules = sorted(path.stem for path in (root / "src").glob("*.py"))
    assert sorted(pyproject["tool"]["setuptools"]["py-modules"]) == modules
    assert pyproject["project"]["requires-python"] == ">=3.12"


@pytest.mark.blackbox
def test_ut85_configurazione_di_esempio(cli_config):
    """UT-85: the example is valid and ignores the features that
    dataset_config.json excludes for its dataset."""
    root = Path(__file__).resolve().parents[2]
    config = cli_config.resolve_config(cli_config.load_json(root / "config.example.json"))
    defaults = json.loads((root / "src" / "config" / "dataset_config.json").read_text(encoding="utf-8"))
    assert config.ignore_features == defaults[config.dataset]["ignore_features"]
