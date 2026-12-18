"""Casi UT-46…UT-48 di S7 result_handlers."""

from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def handlers(importa):
    return importa("utils.result_handlers")


@pytest.fixture
def cartella_results(handlers, tmp_path, monkeypatch):
    """results/ vuota di una radice finta.

    export_streamlined_results scrive in <cartella del modulo>/../../results:
    basta spostare __file__ del modulo (e non os.path.abspath, che è di tutto
    il processo) e creare le cartelle, che nel repository esistono già.
    Serve anche src/utils: su Linux e macOS un percorso con «..» si risolve
    solo se le cartelle che attraversa esistono.
    """
    moduli = tmp_path / "src" / "utils"
    moduli.mkdir(parents=True)
    monkeypatch.setattr(handlers, "__file__", str(moduli / "result_handlers.py"))
    cartella = tmp_path / "results"
    cartella.mkdir()
    return cartella


@pytest.mark.whitebox
def test_ut46_export_lista_vuota(handlers, capsys):
    """UT-46, R30: None e «No results to export.»."""
    assert handlers.export_streamlined_results([], "x.csv") is None
    assert "No results to export." in capsys.readouterr().out


@pytest.mark.whitebox
def test_ut47_export_senza_sintomi_esportabili(handlers, cartella_results):
    """UT-47, R31: un result_entry con il solo sintomo K, pre None: None e
    nessun file nuovo in results/."""
    entry = {"mutation_source_feature": "x", "dataset": "x.csv",
             "mutation_source_feature_type": "numeric", "mutation_type": "scale_values",
             "sensitive_attr_analyzed": "x", "pre_K": None, "post_K": 1}
    assert handlers.export_streamlined_results([entry], "x.csv") is None
    assert list(cartella_results.iterdir()) == []


@pytest.mark.blackbox
def test_ut48_export_schema_delta_e_percentuale_con_pre_zero(handlers, cartella_results):
    """UT-48, CE34, VL15: results_zz_<timestamp>.csv in results/, 12 colonne,
    righe solo per A e B; B con pre 0 ha % 0 (caratterizzazione di PR-02)."""
    entry = {"mutation_source_feature": "x", "dataset": "zz.csv",
             "mutation_source_feature_type": "numeric", "mutation_type": "scale_values",
             "sensitive_attr_analyzed": "x", "pre_A": 2, "post_A": 3,
             "pre_B": 0, "post_B": 5, "pre_C": None, "post_C": 1}
    output = Path(handlers.export_streamlined_results([entry], "zz.csv"))
    assert output.parent.resolve() == cartella_results.resolve()
    assert output.name.startswith("results_zz_") and output.suffix == ".csv"
    df = pd.read_csv(output)
    assert list(df.columns) == ["column", "dataset", "column_type", "mutation_type", "is_sensitive",
        "sensitive_attr_analyzed", "symptom_name", "pre_symptom_value", "post_symptom_value",
        "symptom_difference", "symptom_abs_difference", "symptom_percent_change"]
    assert list(df["symptom_name"]) == ["A", "B"]
    assert list(df["symptom_percent_change"]) == pytest.approx([50, 0])
    assert list(df["symptom_abs_difference"]) == pytest.approx([1, 5])
    assert list(df["symptom_difference"]) == pytest.approx([1, 5])
