"""Casi di FadePipeline (src/pipeline.py, CR-01): UT-60…UT-64.

Il flusso completo, export compreso, è coperto dai casi di sistema di UC-01.
"""

import pandas as pd
import pytest


@pytest.fixture
def FadePipeline(importa):
    return importa("pipeline").FadePipeline


@pytest.fixture
def df():
    return pd.DataFrame({
        "eta": [20 + (7 * i) % 41 for i in range(60)],
        "colore": [("red", "green", "blue")[i % 3] for i in range(60)],
        "y": [int(i % 4 == 0) for i in range(60)],
    })


@pytest.fixture
def operatore_finto(importa):
    """Un operatore, non registrato, che sostituisce la colonna con valori dati."""
    base = importa("mutation.mutation_operator").MutationOperator

    class Finto(base):
        name = "finto"
        column_types = ("numeric", "categorical")

        def __init__(self, valori):
            super().__init__()
            self.valori = valori

        def _mutate(self, df, column):
            df[column] = self.valori
            return df.index
    return Finto


@pytest.mark.blackbox
def test_ut60_sottoinsieme_di_operatori_e_sintomi(FadePipeline, df):
    """UT-60: la pipeline usa solo gli operatori e i sintomi scelti; senza
    scelta li usa tutti."""
    esito = FadePipeline(operators=["scale_values", "add_noise"],
                         symptoms=["Kurtosis", "Gini Index"]).run_experiments(df, "d.csv", "y")

    assert esito.features == ["eta", "colore"]
    assert [(t["column"], t["mutation"]) for t in esito.transformed_datasets] == [
        ("eta", "scale_values"), ("colore", "add_noise")]
    assert len(esito.results) == 4  # 2 esperimenti × 2 attributi
    for riga in esito.results:
        assert [k for k in riga if k.startswith(("pre_", "post_"))] == [
            "pre_Gini Index", "pre_Kurtosis", "post_Gini Index", "post_Kurtosis"]

    completa = FadePipeline()
    assert len(completa.operators) == 5
    assert len(completa.symptoms) == 13


@pytest.mark.blackbox
def test_ut61_parametri_degli_operatori(FadePipeline, df):
    """UT-61: operator_params arriva agli operatori; il dataset in ingresso non cambia."""
    originale = df.copy()
    pipeline = FadePipeline(operators=["scale_values"], symptoms=["Gini Index"],
                            operator_params={"scale_values": {"percentage": 100, "min_factor": 3, "max_factor": 3}})

    esito = pipeline.run_experiments(df, "d.csv", "y")

    assert esito.transformed_datasets[0]["data"]["eta"].equals(originale["eta"] * 3)
    pd.testing.assert_frame_equal(df, originale)


@pytest.mark.blackbox
@pytest.mark.parametrize("configurazione", [
    pytest.param({"operators": ["inesistente"]}, id="operatore-sconosciuto"),
    pytest.param({"symptoms": ["gini index"]}, id="sintomo-sconosciuto"),
    pytest.param({"operators": []}, id="nessun-operatore"),
    pytest.param({"operator_params": {"add_noise": {"percentage": 200}}}, id="parametro-non-valido"),
])
def test_ut62_configurazione_non_valida(FadePipeline, configurazione):
    """UT-62: la configurazione si controlla alla creazione, non durante gli esperimenti."""
    with pytest.raises(ValueError):
        FadePipeline(**configurazione)


@pytest.mark.blackbox
def test_ut63_un_esperimento_fallito_non_ferma_gli_altri(FadePipeline, df, capsys):
    """UT-63, UC-01 A7: una colonna booleana conta come numerica ma gli
    operatori numerici la rifiutano, come nella baseline; gli esperimenti
    successivi si eseguono."""
    df.insert(0, "socio", [i % 2 == 0 for i in range(60)])

    esito = FadePipeline(operators=["scale_values", "add_noise"],
                         symptoms=["Gini Index"]).run_experiments(df, "d.csv", "y")

    assert ("Error applying scale_values to 'socio': The feature socio is not a numerical type."
            in capsys.readouterr().out)
    assert [(t["column"], t["mutation"]) for t in esito.transformed_datasets] == [
        ("eta", "scale_values"), ("colore", "add_noise")]


@pytest.mark.whitebox
@pytest.mark.parametrize("prima, dopo, atteso", [
    pytest.param(["a", "b"], ["a", "a"], "Data Statistical Parity: 1.000 -> (N/A)", id="non-piu-calcolabile"),
    pytest.param(["a", "a"], ["a", "b"], "Data Statistical Parity: (N/A) -> 1.000", id="ora-calcolabile"),
])
def test_ut64_sintomo_calcolabile_solo_prima_o_solo_dopo(FadePipeline, operatore_finto, capsys, prima, dopo, atteso):
    """UT-64: con una sola categoria i gruppi non si inferiscono; il sintomo
    vale None e la console riporta (N/A)."""
    df = pd.DataFrame({"c": prima * 5, "y": [0, 1] * 5})
    pipeline = FadePipeline(symptoms=["Data Statistical Parity"])
    pipeline.operators = [operatore_finto(dopo * 5)]

    esito = pipeline.run_experiments(df, "d.csv", "y")

    assert len(esito.results) == 1
    assert atteso in capsys.readouterr().out
