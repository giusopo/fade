"""Black-box system cases TC-CLI01…TC-CLI02 for CR-02."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _fade(*args, env=None):
    ambiente = dict(os.environ)
    ambiente["NLTK_DATA"] = "/tmp/fade-nltk"
    if env:
        ambiente.update(env)
    entrypoint = Path(sys.executable).with_name("fade")
    command = [str(entrypoint), *args] if entrypoint.exists() else [sys.executable, "-m", "cli", *args]
    return subprocess.run(
        command, cwd=os.getcwd(), capture_output=True, text=True,
        encoding="utf-8", env=ambiente, timeout=180,
    )


def test_tc_cli01_run_config_precedenza_output(tmp_path):
    """TC-CLI01: config JSON, CLI override and effective config are observable."""
    entrypoint = Path(sys.executable).with_name("fade")
    if not entrypoint.exists() and shutil.which("fade") is None:
        raise AssertionError("editable entry point 'fade' non disponibile")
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
