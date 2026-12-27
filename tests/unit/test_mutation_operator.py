"""Casi UT-36…UT-45 di S2 MutationOperator."""

import importlib
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def operator(importa):
    return importa("mutation.mutation_operator").MutationOperator


@pytest.fixture
def dati_s2():
    return pd.DataFrame({
        "f": np.arange(100, dtype=float), "i": np.arange(100) * 3,
        "c": np.repeat(["a", "b", "c", "d"], 25),
        "t": [f"w{k} teacher" for k in range(100)], "one": ["x"] * 100,
        "y": np.arange(100) % 2,
    })


@pytest.fixture
def wordnet_finto(operator, monkeypatch):
    """WordNet ridotto: «teacher» ha due sinonimi, nessun'altra parola ne ha.

    Sostituisce il nome wordnet nel modulo di FADE, così i casi non dipendono
    dal corpus installato né dalla sua versione.
    """
    modulo = importlib.import_module(operator.__module__)
    lemmi = [SimpleNamespace(name=lambda n=n: n) for n in ("instructor", "educator")]

    def synsets(parola):
        return [SimpleNamespace(lemmas=lambda: lemmi)] if parola == "teacher" else []

    monkeypatch.setattr(modulo, "wordnet", SimpleNamespace(synsets=synsets))
    return modulo


@pytest.mark.whitebox
def test_ut36_operatori_rifiutano_input_non_validi(operator, dati_s2):
    """UT-36, R25-R29: ValueError per ogni input non valido, con i messaggi di RE §6.3."""
    op = operator(dati_s2)
    for chiamata in (
        lambda: op.increment_decrement_feature("missing"),
        lambda: op.increment_decrement_feature("f", 101),
        lambda: op.increment_decrement_feature("f", -1),
        lambda: op.scale_values("missing"),
        lambda: op.scale_values("f", 101),
        lambda: op.category_flip("missing"),
        lambda: op.replace_synonyms("missing"),
        lambda: op.replace_synonyms("t", 101),
        lambda: op.replace_synonyms("t", 10, -1),
        lambda: op.add_noise("missing"),
        lambda: op.add_noise("t", 101),
    ):
        with pytest.raises(ValueError):
            chiamata()
    with pytest.raises(ValueError, match="not a numerical type"):
        op.increment_decrement_feature("c")
    with pytest.raises(ValueError, match="not a numerical type"):
        op.scale_values("c")
    with pytest.raises(ValueError, match="at least 2 categories"):
        op.category_flip("one")


@pytest.mark.blackbox
def test_ut37_increment_decrement_float_20_percent(operator, dati_s2):
    """UT-37, CE20: da 1 a 20 righe cambiate, solo in f, |Δ| ≤ 5% del range.

    I valori non sono limitati a [min, max]: vicino ai bordi possono uscirne
    (RE §6.3 non prevede limiti).
    """
    random.seed(67); np.random.seed(67)
    originale = dati_s2.copy()
    nuovo = operator(dati_s2).increment_decrement_feature("f", 20)
    cambiate = nuovo["f"] != originale["f"]
    assert 1 <= cambiate.sum() <= 20
    assert nuovo.drop(columns="f").equals(originale.drop(columns="f"))
    assert ((nuovo["f"] - originale["f"]).abs() <= 0.05 * 99 + 1e-9).all()
    assert nuovo["f"].dtype == originale["f"].dtype
    assert dati_s2.equals(originale)


@pytest.mark.blackbox
def test_ut38_increment_decrement_intero_preserva_tipo(operator, dati_s2):
    """UT-38, CE21: tipo intero, |Δ| < 5% del range + 1 (troncamento), al più 20 righe."""
    np.random.seed(67)
    nuovo = operator(dati_s2).increment_decrement_feature("i", 20)
    assert pd.api.types.is_integer_dtype(nuovo["i"])
    assert (nuovo["i"] != dati_s2["i"]).sum() <= 20
    assert ((nuovo["i"] - dati_s2["i"]).abs() < 0.05 * 297 + 1).all()


@pytest.mark.blackbox
def test_ut39_scale_float_e_intero(operator, dati_s2):
    """UT-39, CE22, CE23: al più 20 righe, nuovo/vecchio in [0,8; 1,2], i resta intera.

    Per la colonna intera il valore è arrotondato, quindi il limite vale a
    meno di 0,5: 0,8·v − 0,5 ≤ nuovo ≤ 1,2·v + 0,5.
    """
    random.seed(67); np.random.seed(67)
    op = operator(dati_s2)
    f = op.scale_values("f", 20)
    i = op.scale_values("i", 20)
    assert (f["f"] != dati_s2["f"]).sum() <= 20
    non_nulli = dati_s2["f"] != 0
    rapporto = f.loc[non_nulli, "f"] / dati_s2.loc[non_nulli, "f"]
    assert rapporto.between(0.8, 1.2).all()
    assert pd.api.types.is_integer_dtype(i["i"])
    assert (i["i"] != dati_s2["i"]).sum() <= 20
    assert i["i"].between(0.8 * dati_s2["i"] - 0.5, 1.2 * dati_s2["i"] + 0.5).all()


@pytest.mark.blackbox
def test_ut40_category_flip_con_valori_mancanti(operator, dati_s2, importa):
    """UT-40, CE24: valori tra le 4 categorie, almeno una riga cambiata,
    altre colonne invariate; con 10 mancanti nessuna eccezione.

    FADE applica gli operatori solo al dataset pulito: main.py chiama prima
    DataPreprocessor.clean_data_only, che elimina sempre le righe con valori
    mancanti (main.py:36, preprocessor.py:281-282). Il caso con i mancanti
    segue la stessa sequenza: le 10 righe vengono eliminate e il flip lavora
    sulle 90 restanti, senza produrre valori mancanti. Su dati non puliti
    category_flip userebbe il mancante come categoria di destinazione: è fuori
    dall'uso previsto e il caso non lo verifica: la classe CE25 (colonna con
    valori mancanti) non arriva all'operatore (DI §3.2).
    """
    random.seed(67)
    originale = dati_s2.copy()
    nuovo = operator(dati_s2).category_flip("c")
    assert set(nuovo["c"]) <= {"a", "b", "c", "d"}
    assert (nuovo["c"] != originale["c"]).sum() >= 1
    assert nuovo.drop(columns="c").equals(originale.drop(columns="c"))

    con_mancanti = dati_s2.copy()
    con_mancanti.loc[:9, "c"] = None
    pulito, _ = importa("data.preprocessor").DataPreprocessor().clean_data_only(con_mancanti)
    assert len(pulito) == 90 and pulito["c"].notna().all()
    random.seed(67)
    nuovo = operator(pulito).category_flip("c")
    assert nuovo.index.equals(pulito.index)
    assert nuovo["c"].notna().all()
    assert set(nuovo["c"]) <= {"a", "b", "c", "d"}
    assert (nuovo["c"] != pulito["c"]).sum() >= 1
    assert nuovo.drop(columns="c").equals(pulito.drop(columns="c"))


@pytest.mark.blackbox
def test_ut41_sinonimi_parole_senza_sinonimi_e_none(operator, dati_s2, wordnet_finto):
    """UT-41, CE26, CE27, CE28: da 1 a 10 righe cambiate, solo in t; «qzxv»
    invariata; None invariati."""
    random.seed(67); np.random.seed(67)
    originale = dati_s2.copy()
    nuovo = operator(dati_s2).replace_synonyms("t", 10, 15)
    cambiate = nuovo["t"] != originale["t"]
    assert 1 <= cambiate.sum() <= 10
    assert nuovo.drop(columns="t").equals(originale.drop(columns="t"))
    assert set(nuovo.loc[cambiate, "t"].str.split().str[1]) <= {"instructor", "educator"}
    assert operator(dati_s2)._synonym_replacement("qzxv", 15) == "qzxv"
    soli_none = pd.DataFrame({"t": [None] * 100})
    assert operator(soli_none).replace_synonyms("t", 10, 15)["t"].isna().all()


@pytest.mark.blackbox
def test_ut42_add_noise_fino_a_45_categorie(operator, dati_s2):
    """UT-42, CE29, CE31, VL12 (45 valori): al più 10 righe cambiate; ogni
    categoria diventa un solo valore rumoroso; i None restano None.

    «Un solo valore rumoroso» vale per le righe scelte: le altre righe della
    categoria restano originali. Le 4 categorie hanno due caratteri: con le
    lettere singole di dati_s2["c"] _introduce_noise non cambia niente (VL13)
    e il caso non verificherebbe nulla.
    """
    random.seed(67); np.random.seed(67)
    quattro = pd.DataFrame({"c": [f"v{k % 4}" for k in range(100)]})
    nuovo = operator(quattro).add_noise("c", 10)
    cambiate = nuovo["c"] != quattro["c"]
    assert 1 <= cambiate.sum() <= 10
    assert (nuovo.loc[cambiate, "c"].groupby(quattro.loc[cambiate, "c"]).nunique() == 1).all()

    con_none = pd.DataFrame({"t": [None] * 50 + [f"v{k % 4}" for k in range(50)]})
    nuovo = operator(con_none).add_noise("t", 100)
    assert nuovo["t"].iloc[:50].isna().all()
    assert (nuovo["t"].iloc[50:].groupby(con_none["t"].iloc[50:]).nunique() == 1).all()

    valori_45 = pd.DataFrame({"t": [f"val{k:02d}" for k in range(45)] * 2})
    nuovo = operator(valori_45).add_noise("t", 100)
    assert (nuovo["t"].groupby(valori_45["t"]).nunique() == 1).all()


@pytest.mark.blackbox
def test_ut43_add_noise_piu_di_45_e_none(operator, dati_s2):
    """UT-43, CE30, CE31, VL12 (46 valori): al più 10 righe cambiate; i None
    restano None; con 46 valori distinti ogni riga riceve un rumore proprio."""
    random.seed(67); np.random.seed(67)
    nuovo = operator(dati_s2).add_noise("t", 10)
    assert (nuovo["t"] != dati_s2["t"]).sum() <= 10

    con_none = pd.DataFrame({"t": [f"value {k}" for k in range(50)] + [None] * 50})
    nuovo = operator(con_none).add_noise("t", 100)
    assert nuovo["t"].iloc[50:].isna().all()

    valori_46 = pd.DataFrame({"t": [f"val{k:02d}" for k in range(46)] * 2})
    nuovo = operator(valori_46).add_noise("t", 100)
    assert (nuovo["t"].groupby(valori_46["t"]).nunique() > 1).any()


@pytest.mark.blackbox
def test_ut44_introduce_noise_limiti_di_lunghezza(operator):
    """UT-44, VL13, VL14, CE32: «a» invariata; lunghezza diversa al più di 3."""
    random.seed(67)
    op = operator(pd.DataFrame())
    assert op._introduce_noise("a") == "a"
    for testo in ("ab", "teacher", "sixteen chars!!!"):
        alterato = op._introduce_noise(testo)
        assert abs(len(alterato) - len(testo)) <= 3


@pytest.mark.blackbox
def test_ut45_operatori_riproducibili_con_stesso_seme(operator, dati_s2, wordnet_finto):
    """UT-45, CE33: due chiamate con lo stesso seme danno DataFrame identici."""
    def esegui():
        random.seed(67); np.random.seed(67)
        op = operator(dati_s2)
        return [op.increment_decrement_feature("f"), op.scale_values("f"),
                op.category_flip("c"), op.replace_synonyms("t"), op.add_noise("t")]
    for a, b in zip(esegui(), esegui()):
        pd.testing.assert_frame_equal(a, b)
