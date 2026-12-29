"""Casi di unità di S6 DataPreprocessor (src/data/preprocessor.py): UT-04…UT-15
e UT-86.

Rami di riferimento: da R04 a R19. Tutti i casi sono
white-box: S6 non è descritto in RE §6.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.whitebox


@pytest.fixture
def modulo_preprocessor(importa):
    return importa("data.preprocessor")


@pytest.fixture
def preprocessor(modulo_preprocessor):
    """Un DataPreprocessor nuovo, con la configurazione della copia isolata."""
    return modulo_preprocessor.DataPreprocessor()


# --- _load_config ------------------------------------------------------------

def test_ut04_load_config_baseline(preprocessor, copia_isolata):
    """UT-04, R04: il file di configurazione viene aperto e letto."""
    file_config = copia_isolata / "src" / "config" / "dataset_config.json"

    config = preprocessor._load_config()

    assert config == json.loads(file_config.read_text(encoding="utf-8"))
    assert config["adult.csv"]["ignore_features"] == ["fnlwgt", "education.num"]


def test_ut05_load_config_apertura_fallita(preprocessor, modulo_preprocessor,
                                           monkeypatch, capsys):
    """UT-05, R05: l'apertura del file fallisce, si usa la configurazione di ripiego."""
    def open_che_fallisce(*args, **kwargs):
        raise OSError("apertura simulata fallita")

    # open è cercato prima tra le globali del modulo, poi tra i builtin:
    # così fallisce solo l'apertura fatta da preprocessor.py.
    monkeypatch.setattr(modulo_preprocessor, "open", open_che_fallisce, raising=False)

    config = preprocessor._load_config()

    assert config == {"default": {"ignore_features": []}}
    assert "Warning: Could not load dataset config" in capsys.readouterr().out


# --- drop_ignored_features ---------------------------------------------------

def test_ut06_drop_ignored_features_dataset_name_none(preprocessor):
    """UT-06, R10: con dataset_name None il DataFrame torna invariato."""
    df = pd.DataFrame({"fnlwgt": [1, 2], "age": [30, 40]})
    atteso = df.copy()

    risultato = preprocessor.drop_ignored_features(df, None)

    assert risultato is df
    pd.testing.assert_frame_equal(risultato, atteso)
    assert preprocessor.preprocessing_info["features_ignored"] == 0


def test_ut07_drop_ignored_features_una_sola_presente(preprocessor):
    """UT-07, R11: voce «adult.csv»; delle due feature da escludere c'è solo fnlwgt."""
    df = pd.DataFrame({"fnlwgt": [1, 2], "age": [30, 40], "income": [0, 1]})

    risultato = preprocessor.drop_ignored_features(df, "adult.csv")

    assert list(risultato.columns) == ["age", "income"]
    assert preprocessor.preprocessing_info["features_ignored"] == 1


def test_ut08_drop_ignored_features_voce_default(preprocessor):
    """UT-08, R12: dataset senza voce, si usano le feature della voce «default».

    Nella baseline la voce default è vuota: per rendere osservabile il ramo la
    configurazione, che è un input dell'unità, ha una voce default non vuota.
    """
    preprocessor.config = {
        "default": {"ignore_features": ["id"]},
        "adult.csv": {"ignore_features": ["fnlwgt"]},
    }
    df = pd.DataFrame({"id": [1, 2], "fnlwgt": [5, 6], "age": [30, 40]})

    risultato = preprocessor.drop_ignored_features(df, "senza_voce.csv")

    assert list(risultato.columns) == ["fnlwgt", "age"]
    assert preprocessor.preprocessing_info["features_ignored"] == 1


# --- identify_feature_types --------------------------------------------------

@pytest.fixture
def df_quattro_tipi():
    return pd.DataFrame({
        "intera": [1, 2, 3],
        "reale": [1.5, 2.5, 3.5],
        "testo_2": ["a", "b", "a"],
        "testo_3": ["a", "b", "c"],
        # Colonna in più, per coprire
        # il ramo falso di L85: nessuno dei tre tipi riconosciuti.
        "data": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
    })


@pytest.mark.parametrize("colonna, tipo, sottotipo", [
    pytest.param("intera", "numeric", "integer", id="R06-numeric-integer"),
    pytest.param("reale", "numeric", "float", id="R07-numeric-float"),
    pytest.param("testo_2", "categorical", "binary", id="R08-categorical-binary"),
    pytest.param("testo_3", "categorical", "nominal", id="R09-categorical-nominal"),
    pytest.param("data", None, None, id="L85-falso-datetime"),
])
def test_ut09_identify_feature_types(preprocessor, df_quattro_tipi, colonna, tipo, sottotipo):
    """UT-09, R06-R09: int, float, testo con 2 valori, testo con 3 valori."""
    tipi = preprocessor.identify_feature_types(df_quattro_tipi)

    assert tipi[colonna]["type"] == tipo
    assert tipi[colonna]["sub_type"] == sottotipo
    assert preprocessor.feature_types is tipi


# --- handle_missing_values ---------------------------------------------------

def test_ut10_handle_missing_values_input_non_dataframe(preprocessor):
    """UT-10, R13: l'input non è un DataFrame."""
    with pytest.raises(TypeError):
        preprocessor.handle_missing_values([[1, 2], [3, 4]])


def test_ut11_handle_missing_values_dataframe_vuoto(preprocessor):
    """UT-11, R14: DataFrame vuoto, con le colonne ma senza righe."""
    df = pd.DataFrame({"age": [], "color": [], "y": []})

    with pytest.raises(ValueError, match="Input DataFrame is empty"):
        preprocessor.handle_missing_values(df)


def test_ut12_handle_missing_values_righe_rimosse(preprocessor):
    """UT-12, R15: 4 righe, una con «?» e una con NaN; ne restano 2."""
    df = pd.DataFrame({
        "a": [1, 2, 3, 4],
        "b": ["x", "?", "y", "z"],
        "c": [1.0, 2.0, np.nan, 4.0],
    })

    risultato = preprocessor.handle_missing_values(df)

    assert len(risultato) == 2
    assert list(risultato["a"]) == [1, 4]
    assert preprocessor.preprocessing_info["missing_handled"] == 2


def test_ut13_handle_missing_values_nessun_mancante(preprocessor):
    """UT-13, R16: nessun valore mancante, stesse righe."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})

    risultato = preprocessor.handle_missing_values(df)

    pd.testing.assert_frame_equal(risultato, df)
    assert preprocessor.preprocessing_info["missing_handled"] == 0


def test_ut14_handle_missing_values_ogni_riga_con_un_mancante(preprocessor):
    """UT-14, R17: ogni riga ha un mancante, non resta nessuna riga."""
    df = pd.DataFrame({
        "a": ["?", "x", "y"],
        "b": [1.0, np.nan, np.nan],
    })

    with pytest.raises(ValueError, match="All rows contained missing values"):
        preprocessor.handle_missing_values(df)


# --- clean_data_only ---------------------------------------------------------

def test_ut15_clean_data_only(preprocessor):
    """UT-15, R18 e R19: input non valido, poi due chiamate su dataset diversi."""
    # R18: input non DataFrame.
    with pytest.raises(TypeError):
        preprocessor.clean_data_only("non un DataFrame", "adult.csv")

    # Prima chiamata: «?» solo in fnlwgt (riga 0) e in workclass (riga 1).
    # fnlwgt viene esclusa prima della rimozione dei mancanti, quindi la
    # riga 0 resta e si perde solo la riga 1.
    df_adult = pd.DataFrame({
        "fnlwgt": ["?", "10", "20"],
        "age": [30, 40, 50],
        "workclass": ["Private", "?", "State-gov"],
    })
    pulito_1, info_1 = preprocessor.clean_data_only(df_adult, "adult.csv")

    assert list(pulito_1.columns) == ["age", "workclass"]
    assert list(pulito_1["age"]) == [30, 50]
    assert info_1["features_ignored"] == 1
    assert info_1["missing_handled"] == 1

    # R19: seconda chiamata su un dataset senza voce e senza mancanti.
    # preprocessing_info riparte da zero (L267-L271).
    df_altro = pd.DataFrame({"x": [1, 2], "y": [0, 1]})
    pulito_2, info_2 = preprocessor.clean_data_only(df_altro, "altro.csv")

    pd.testing.assert_frame_equal(pulito_2, df_altro)
    assert info_2 == {"features_ignored": 0, "missing_handled": 0, "categorical_encoded": 0}


def test_ut86_identify_feature_types_senza_funzioni_deprecate(preprocessor):
    """UT-86: il riconoscimento dei tipi non usa funzioni deprecate di pandas."""
    df = pd.DataFrame({"c": pd.Categorical(["a", "b", "a"]), "o": ["x", "y", "z"], "n": [1, 2, 3]})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tipi = preprocessor.identify_feature_types(df)

    assert [tipi[colonna]["type"] for colonna in df] == ["categorical", "categorical", "numeric"]
