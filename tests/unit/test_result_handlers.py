"""Casi UT-46…UT-49 di S7 e S8."""

import pandas as pd
import pytest


@pytest.fixture
def handlers(importa):
    return importa("utils.result_handlers")


@pytest.mark.whitebox
def test_ut46_export_lista_vuota(handlers, tmp_path, capsys):
    assert handlers.export_streamlined_results([], "x.csv") is None
    assert "No results to export." in capsys.readouterr().out


@pytest.mark.whitebox
def test_ut47_export_senza_sintomi_esportabili(handlers, tmp_path, monkeypatch):
    monkeypatch.setattr(handlers.os.path, "abspath", lambda _: str(tmp_path / "src/utils/result_handlers.py"))
    entry = {"mutation_source_feature": "x", "dataset": "x.csv",
             "mutation_source_feature_type": "numeric", "mutation_type": "scale_values",
             "sensitive_attr_analyzed": "x", "pre_K": None, "post_K": 1}
    assert handlers.export_streamlined_results([entry], "x.csv") is None
    assert list(tmp_path.rglob("results_*.csv")) == []


@pytest.mark.blackbox
def test_ut48_export_schema_delta_e_percentuale_con_pre_zero(handlers, tmp_path, monkeypatch):
    monkeypatch.setattr(handlers.os.path, "abspath", lambda _: str(tmp_path / "src/utils/result_handlers.py"))
    (tmp_path / "src" / "utils").mkdir(parents=True)
    (tmp_path / "results").mkdir()
    entry = {"mutation_source_feature": "x", "dataset": "zz.csv",
             "mutation_source_feature_type": "numeric", "mutation_type": "scale_values",
             "sensitive_attr_analyzed": "x", "pre_A": 2, "post_A": 3,
             "pre_B": 0, "post_B": 5, "pre_C": None, "post_C": 1}
    output = handlers.export_streamlined_results([entry], "zz.csv")
    df = pd.read_csv(output)
    assert list(df.columns) == ["column", "dataset", "column_type", "mutation_type", "is_sensitive",
        "sensitive_attr_analyzed", "symptom_name", "pre_symptom_value", "post_symptom_value",
        "symptom_difference", "symptom_abs_difference", "symptom_percent_change"]
    assert list(df["symptom_name"]) == ["A", "B"]
    assert list(df["symptom_percent_change"]) == pytest.approx([50, 0])
    assert list(df["symptom_abs_difference"]) == pytest.approx([1, 5])

