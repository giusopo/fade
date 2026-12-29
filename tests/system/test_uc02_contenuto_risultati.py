"""Casi di sistema di UC-02 sul contenuto dei file di risultati (TCS §4.3), parte B.

Da TC-A02 a TC-A04 e da TC-A06 a TC-A09: righe valide (RV), numero di dataset
(ND), file per dataset (FD), esperimenti (EX) e andamento dei sintomi (TR).
results/ della copia contiene solo i file del caso, tranne in TC-A02 (TCS
§4.1). I file seguono lo schema T(d, s) di TCS §2.2 (fixture risultati_uc02).
"""

import numpy as np
import pandas as pd
import pytest
import scipy


def leggi_analisi(copia):
    return pd.read_csv(copia.results / "fade_analysis.csv")


def leggi_sensibilita(copia):
    return pd.read_csv(copia.results / "symptom_sensitivity_results.csv")


def verifica_esito_t_toy_10(copia, esito):
    """Oracolo di TC-A03 su fade_analysis.csv, symptom_sensitivity_results.csv e console."""
    analisi = leggi_analisi(copia).set_index("Feature")
    assert analisi["CFS_Score"].to_dict() == pytest.approx(
        {"c1": 5, "c2": 10, "c3": 15, "c4": 20, "c5": 25})
    assert np.quantile(analisi["CFS_Score"], 0.80) == pytest.approx(21)  # soglia
    assert analisi.index[analisi["Is_High_Risk"]].tolist() == ["c5"]
    assert "Identified 1 High-Risk Fragile Mutation Events." in esito.stdout

    sensibilita = leggi_sensibilita(copia)
    assert sensibilita["Symptom"].tolist() == ["S1", "S2"]  # in quest'ordine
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


def test_tc_a02_nessuna_riga_valida(nuova_copia, risultati_uc02):
    """TC-A02 (RS1, ND1, FD1, RV3): file della baseline tranne results*.csv,
    più un results_toy_….csv di 2 righe con Δ% infinita.

    Senza righe valide la CFS non si calcola e lo script termina con il
    KeyError 'Is_High_Risk' non gestito (RE §8.3, punto 10).
    """
    copia = nuova_copia()
    for file in copia.results.glob("results*.csv"):
        file.unlink()
    prima = {file.name: file.read_bytes() for file in copia.results.iterdir() if file.is_file()}
    toy = risultati_uc02.tabella([risultati_uc02.riga("toy", k, "S1", 0, 5) for k in (1, 2)])
    toy["symptom_percent_change"] = np.inf
    risultati_uc02.scrivi(toy, copia.results, "toy")

    esito = copia.esegui_analisi()

    assert "KeyError: 'Is_High_Risk'" in esito.stderr, esito.stderr[-3000:]
    assert esito.returncode == 1
    assert len(pd.read_csv(copia.results / "results.csv")) == 2
    assert set(prima) == {"fade_analysis.csv", "symptom_sensitivity_results.csv"}
    for nome, contenuto in prima.items():
        assert (copia.results / nome).read_bytes() == contenuto, f"{nome} è cambiato"


def test_tc_a03_un_dataset_cinque_esperimenti(nuova_copia, risultati_uc02):
    """TC-A03 (RS1, ND1, FD1, RV1, EX1, TR1): T(toy, 10)."""
    copia = nuova_copia(con_results=False)
    risultati_uc02.scrivi(risultati_uc02.t("toy", 10), copia.results, "toy")

    esito = copia.esegui_analisi()

    assert esito.returncode == 0, esito.stderr[-3000:]
    assert len(pd.read_csv(copia.results / "results.csv")) == 10
    verifica_esito_t_toy_10(copia, esito)


def test_tc_a04_righe_con_variazione_infinita_o_mancante(nuova_copia, risultati_uc02):
    """TC-A04 (RS1, ND1, FD1, RV2, EX1, TR1): T(toy, 10) più due righe di un
    sintomo S3, una con Δ% infinita e una con Δ% vuota, che vengono scartate."""
    copia = nuova_copia(con_results=False)
    s3 = risultati_uc02.tabella([risultati_uc02.riga("toy", k, "S3", 0, 5) for k in (1, 2)])
    s3["symptom_percent_change"] = [np.inf, np.nan]  # NaN diventa una cella vuota nel CSV
    risultati_uc02.scrivi(pd.concat([risultati_uc02.t("toy", 10), s3], ignore_index=True),
                          copia.results, "toy")

    esito = copia.esegui_analisi()

    assert esito.returncode == 0, esito.stderr[-3000:]
    verifica_esito_t_toy_10(copia, esito)


def test_tc_a06_due_file_dello_stesso_dataset(nuova_copia, risultati_uc02):
    """TC-A06 (RS1, ND1, FD2, RV1, EX1, TR1): T(toy, 10) e T(toy, 20) con
    timestamp diversi; la CFS è la media delle due esecuzioni."""
    copia = nuova_copia(con_results=False)
    risultati_uc02.scrivi(risultati_uc02.t("toy", 10), copia.results, "toy",
                          timestamp="20260101_000000")
    risultati_uc02.scrivi(risultati_uc02.t("toy", 20), copia.results, "toy",
                          timestamp="20260101_000001")

    esito = copia.esegui_analisi()

    assert esito.returncode == 0, esito.stderr[-3000:]
    assert len(pd.read_csv(copia.results / "results.csv")) == 20
    analisi = leggi_analisi(copia).set_index("Feature")
    assert analisi["CFS_Score"].to_dict() == pytest.approx(
        {"c1": 7.5, "c2": 15, "c3": 22.5, "c4": 30, "c5": 37.5})
    assert analisi.index[analisi["Is_High_Risk"]].tolist() == ["c5"]
    s1 = leggi_sensibilita(copia).set_index("Symptom").loc["S1"]
    assert s1["Wilcoxon_p"] == pytest.approx(2 / 1024)
    assert s1["Non_Zero_Count"] == 10
    assert s1["p_adj"] == pytest.approx(4 / 1024)
    assert s1["Significant"]


def test_tc_a07_un_solo_esperimento(nuova_copia, risultati_uc02):
    """TC-A07 (RS1, ND1, FD1, RV1, EX2, TR1): solo l'esperimento c1 di T(toy, 10)."""
    copia = nuova_copia(con_results=False)
    t = risultati_uc02.t("toy", 10)
    risultati_uc02.scrivi(t[t["column"] == "c1"], copia.results, "toy")

    esito = copia.esegui_analisi()

    assert esito.returncode == 0, esito.stderr[-3000:]
    analisi = leggi_analisi(copia)
    assert len(analisi) == 1
    assert analisi.loc[0, "CFS_Score"] == pytest.approx(5)
    assert not analisi["Is_High_Risk"].any()
    assert "Identified 0 High-Risk Fragile Mutation Events." in esito.stdout


def test_tc_a08_due_dataset(nuova_copia, risultati_uc02):
    """TC-A08 (RS1, ND2, FD1, RV1, EX1, TR1): T(toy, 10) e T(big, 100); la
    soglia si calcola per dataset."""
    copia = nuova_copia(con_results=False)
    risultati_uc02.scrivi(risultati_uc02.t("toy", 10), copia.results, "toy")
    risultati_uc02.scrivi(risultati_uc02.t("big", 100), copia.results, "big")

    esito = copia.esegui_analisi()

    assert esito.returncode == 0, esito.stderr[-3000:]
    analisi = leggi_analisi(copia)
    fragili = analisi[analisi["Is_High_Risk"]]
    assert sorted(zip(fragili["Dataset"], fragili["Feature"])) == [
        ("big.csv", "c5"), ("toy.csv", "c5")]
    big = analisi[analisi["Dataset"] == "big.csv"].set_index("Feature")
    assert big["CFS_Score"].to_dict() == pytest.approx(
        {"c1": 50, "c2": 100, "c3": 150, "c4": 200, "c5": 250})
    assert "Identified 2 High-Risk Fragile Mutation Events." in esito.stdout


def test_tc_a09_sintomi_in_diminuzione_e_misti(nuova_copia, risultati_uc02):
    """TC-A09 (RS1, ND1, FD1, RV1, EX1, TR2): come T(toy, 10), ma S1 con
    post = 100 - 10k e S2 con pre 10 e post 11, 9, 12, 8, 13."""
    copia = nuova_copia(con_results=False)
    post_s2 = [11, 9, 12, 8, 13]
    righe = []
    for k in range(1, 6):
        righe.append(risultati_uc02.riga("toy", k, "S1", 100, 100 - 10 * k))
        righe.append(risultati_uc02.riga("toy", k, "S2", 10, post_s2[k - 1]))
    risultati_uc02.scrivi(risultati_uc02.tabella(righe), copia.results, "toy")

    esito = copia.esegui_analisi()

    assert esito.returncode == 0, esito.stderr[-3000:]
    sensibilita = leggi_sensibilita(copia).set_index("Symptom")
    s1, s2 = sensibilita.loc["S1"], sensibilita.loc["S2"]
    assert s1["Trend"] == "Decrease"
    assert s1["Wilcoxon_p"] == pytest.approx(0.0625)
    assert s1["Effect_Size_r"] == pytest.approx(-1)
    assert s2["Trend"] == "Mixed"
    # SciPy 1.13 (the Python 3.9-compatible environment) changed the exact
    # tie handling from the value in the locked Python 3.12 environment.
    expected_p = 0.625 if tuple(map(int, scipy.__version__.split(".")[:2])) < (1, 18) else 0.6875
    assert s2["Wilcoxon_p"] == pytest.approx(expected_p)
    assert s2["Effect_Size_r"] == pytest.approx(1 / 3)
    assert s2["Non_Zero_Count"] == 5
