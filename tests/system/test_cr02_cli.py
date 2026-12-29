"""Black-box system cases TC-CLI01…TC-CLI05 for CR-02."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _fade(*args, env=None):
    """Run the installed ``fade`` command (``fade.exe`` on Windows) of the environment in use."""
    entrypoint = shutil.which("fade", path=str(Path(sys.executable).parent))
    assert entrypoint, "'fade' command not installed: run 'python -m pip install -e .'"
    return subprocess.run(
        [entrypoint, *args], capture_output=True, text=True,
        encoding="utf-8", env={**os.environ, **(env or {})}, timeout=180,
    )


def test_tc_cli01_run_config_precedenza_output(tmp_path):
    """TC-CLI01: config JSON, CLI override and effective config are observable."""
    config_output = tmp_path / "json-results"
    cli_output = tmp_path / "cli-results"
    config = {
        "dataset": "adult.csv", "target": "income", "positive_label": 1,
        "seed": 67, "output": str(config_output),
        "operators": ["scale_values"], "symptoms": ["Gini Index"],
        "operator_params": {"scale_values": {"percentage": 30}},
        "ignore_features": ["fnlwgt", "education.num"],
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    esito = _fade("run", "--config", str(config_path), "--output", str(cli_output))

    assert esito.returncode == 0, esito.stdout[-3000:] + esito.stderr[-3000:]
    assert list(cli_output.glob("results_*.csv"))
    assert not config_output.exists()
    salvate = list(cli_output.glob("fade_config_*.json"))
    assert len(salvate) == 1
    assert json.loads(salvate[0].read_text())["seed"] == 67


def test_tc_cli02_analyze_cartella_inesistente(tmp_path):
    """TC-CLI02: analyze rejects a missing results directory clearly."""
    esito = _fade("analyze", "--output", str(tmp_path / "missing"))
    assert esito.returncode != 0
    assert "Results directory does not exist" in esito.stderr


def test_tc_cli03_run_con_output_cp1252(tmp_path):
    """TC-CLI03: with the encoding of a redirected output on Windows
    ``fade run`` still completes every experiment and exports the results."""
    output = tmp_path / "results"

    esito = _fade("run", "--dataset", "adult.csv", "--target", "income", "--seed", "67",
                  "--operators", "scale_values", "--symptoms", "Gini Index",
                  "--output", str(output), env={"PYTHONIOENCODING": "cp1252"})

    assert esito.returncode == 0, esito.stdout[-3000:] + esito.stderr[-3000:]
    assert "Error applying" not in esito.stdout
    assert len(list(output.glob("results_*.csv"))) == 1
    assert len(list(output.glob("fade_config_*.json"))) == 1


def test_tc_cli04_interattivo_con_output_cp1252(nuova_copia):
    """TC-CLI04: the same for the interactive entry point."""
    copia = nuova_copia(con_results=False)

    esito = copia.esegui_main("mini_num.csv", "y", "1", env_extra={"PYTHONIOENCODING": "cp1252"})

    assert esito.returncode == 0, esito.stdout[-3000:] + esito.stderr[-3000:]
    assert "Error applying" not in esito.stdout
    assert len(copia.file_risultati_nuovi("mini_num.csv")) == 1


def test_tc_cli05_config_interattiva_riproduce_i_risultati(nuova_copia, tmp_path):
    """TC-CLI05: the interactive entry point saves the effective configuration
    too; ``fade run --config`` reproduces the same results from it."""
    copia = nuova_copia(con_results=False)
    interattiva = copia.esegui_main("adult.csv", "income", "1")
    assert interattiva.returncode == 0, interattiva.stdout[-3000:] + interattiva.stderr[-3000:]
    salvate = list(copia.results.glob("fade_config_adult_*.json"))
    assert len(salvate) == 1
    config = json.loads(salvate[0].read_text(encoding="utf-8"))
    assert config["ignore_features"] == ["fnlwgt", "education.num"]
    assert len(config["operators"]) == 5 and len(config["symptoms"]) == 13

    replica = _fade("run", "--config", str(salvate[0]), "--output", str(tmp_path / "replica"))

    assert replica.returncode == 0, replica.stdout[-3000:] + replica.stderr[-3000:]
    nuovi = list((tmp_path / "replica").glob("results_*.csv"))
    assert len(nuovi) == 1
    assert nuovi[0].read_bytes() == copia.file_risultati_nuovi("adult.csv")[0].read_bytes()
