"""Casi di sistema di UC-02 sui file presenti in results/ (TCS §4.3), parte A.

TC-A01 (RS3) e TC-A05 (RS2). results/ della copia contiene solo i file del
caso (TCS §4.1); T(toy, 10) viene dalla fixture risultati_uc02 (TCS §2.2).
"""

import numpy as np
import pandas as pd
import pytest


def descrivi(esito):
    return f"\n--- codice {esito.returncode}\n--- stdout\n{esito.stdout[-3000:]}\n--- stderr\n{esito.stderr[-3000:]}"


def test_tc_a01_nessun_file(nuova_copia):
    """TC-A01 (RS3): né results_*.csv né results.csv."""
    copia = nuova_copia(con_results=False)

    esito = copia.esegui_analisi()

    assert "Error: No data found to analyze." in esito.stdout, descrivi(esito)
    assert esito.returncode == 0, descrivi(esito)
    assert list(copia.results.iterdir()) == []


def test_tc_a05_solo_results_csv(nuova_copia, risultati_uc02):
    """TC-A05 (RS2): solo results.csv, con il contenuto di T(toy, 10).

    Gli altri output sono quelli di TC-A03: CFS di c1…c5 = 5, 10, 15, 20, 25,
    soglia 21, fragile solo c5; S1 Increase e S2 Stable.
    """
    copia = nuova_copia(con_results=False)
    results_csv = copia.results / "results.csv"
    risultati_uc02.t("toy", 10).to_csv(results_csv, index=False)
    contenuto_prima = results_csv.read_bytes()

    esito = copia.esegui_analisi()

    assert esito.returncode == 0, descrivi(esito)
    assert "Loading existing " in esito.stdout, descrivi(esito)
    assert results_csv.read_bytes() == contenuto_prima

    # fade_analysis.csv come in TC-A03.
    analisi = pd.read_csv(copia.results / "fade_analysis.csv")
    assert list(analisi["Dataset"]) == ["toy.csv"] * 5
    assert list(analisi["Feature"]) == ["c1", "c2", "c3", "c4", "c5"]
    assert list(analisi["Mutation"]) == ["scale_values"] * 5
    assert list(analisi["CFS_Score"]) == pytest.approx([5, 10, 15, 20, 25])
    assert np.quantile(analisi["CFS_Score"], 0.80) == pytest.approx(21)
    assert list(analisi["Is_High_Risk"]) == [False, False, False, False, True]
    assert "Identified 1 High-Risk Fragile Mutation Events." in esito.stdout

    # symptom_sensitivity_results.csv come in TC-A03, in quest'ordine.
    sensibilita = pd.read_csv(copia.results / "symptom_sensitivity_results.csv")
    assert list(sensibilita["Symptom"]) == ["S1", "S2"]
    s1, s2 = sensibilita.iloc[0], sensibilita.iloc[1]
    assert s1["Trend"] == "Increase"
    assert s1["Wilcoxon_p"] == pytest.approx(0.0625)
    assert s1["Effect_Size_r"] == pytest.approx(1)
    assert s1["Non_Zero_Count"] == 5
    assert s1["p_adj"] == pytest.approx(0.125)
    assert not s1["Significant"]
    assert s2["Trend"] == "Stable"
    assert s2["Wilcoxon_p"] == pytest.approx(1)
    assert s2["Effect_Size_r"] == pytest.approx(0)
    assert s2["Non_Zero_Count"] == 0
    assert s2["p_adj"] == pytest.approx(1)
