"""Casi UT-36…UT-45 di S2 MutationOperator."""

import random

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


@pytest.mark.whitebox
def test_ut36_operatori_rifiutano_input_non_validi(operator, dati_s2):
    op = operator(dati_s2)
    for chiamata in (
        lambda: op.increment_decrement_feature("missing"),
        lambda: op.increment_decrement_feature("f", 101),
        lambda: op.increment_decrement_feature("f", -1),
        lambda: op.increment_decrement_feature("c"),
        lambda: op.scale_values("missing"),
        lambda: op.scale_values("f", 101),
        lambda: op.scale_values("c"),
        lambda: op.category_flip("missing"),
        lambda: op.category_flip("one"),
        lambda: op.replace_synonyms("missing"),
        lambda: op.replace_synonyms("t", 101),
        lambda: op.replace_synonyms("t", 10, -1),
        lambda: op.add_noise("missing"),
        lambda: op.add_noise("t", 101),
    ):
        with pytest.raises(ValueError):
            chiamata()


@pytest.mark.blackbox
def test_ut37_increment_decrement_float_20_percent(operator, dati_s2):
    random.seed(67); np.random.seed(67)
    originale = dati_s2.copy()
    nuovo = operator(dati_s2).increment_decrement_feature("f", 20)
    assert len(nuovo) == 100
    assert (nuovo["f"] != originale["f"]).sum() <= 20
    assert dati_s2.equals(originale)
    assert ((nuovo["f"] - originale["f"]).abs() <= 0.05 * 99).all()


@pytest.mark.blackbox
def test_ut38_increment_decrement_intero_preserva_tipo(operator, dati_s2):
    np.random.seed(67)
    nuovo = operator(dati_s2).increment_decrement_feature("i", 20)
    assert pd.api.types.is_integer_dtype(nuovo["i"])
    assert (nuovo["i"] != dati_s2["i"]).sum() <= 20


@pytest.mark.blackbox
def test_ut39_scale_float_e_intero(operator, dati_s2):
    random.seed(67); np.random.seed(67)
    op = operator(dati_s2)
    f = op.scale_values("f", 20)
    i = op.scale_values("i", 20)
    assert (f["f"] != dati_s2["f"]).sum() <= 20
    assert pd.api.types.is_integer_dtype(i["i"])
    assert (i["i"] != dati_s2["i"]).sum() <= 20


@pytest.mark.blackbox
def test_ut40_category_flip_con_valori_mancanti(operator):
    random.seed(67)
    df = pd.DataFrame({"c": ["a", "b", None, "a", "b", None] * 10})
    nuovo = operator(df).category_flip("c")
    assert len(nuovo) == len(df)
    assert set(nuovo["c"].dropna()) <= {"a", "b"}
    # None fa parte delle categorie: il flip può sostituirlo o introdurlo.


@pytest.mark.blackbox
def test_ut41_sinonimi_parole_senza_sinonimi_e_none(operator, monkeypatch):
    modulo = operator.__module__
    import importlib
    from types import SimpleNamespace
    m = importlib.import_module(modulo)
    monkeypatch.setattr(m, "wordnet", SimpleNamespace(synsets=lambda parola: []))
    df = pd.DataFrame({"text": ["happy qzx", None] * 50})
    random.seed(67); np.random.seed(67)
    nuovo = operator(df).replace_synonyms("text", 100, 100)
    assert nuovo["text"].tolist() == df["text"].tolist()
    assert m.MutationOperator(df)._synonym_replacement("qzx", 100) == "qzx"


@pytest.mark.blackbox
def test_ut42_add_noise_fino_a_45_categorie(operator):
    random.seed(67)
    df = pd.DataFrame({"t": [f"v{i % 4}" for i in range(100)]})
    nuovo = operator(df).add_noise("t", 10)
    assert (nuovo["t"] != df["t"]).sum() <= 10
    assert nuovo.groupby(df["t"])["t"].nunique().max() <= 2


@pytest.mark.blackbox
def test_ut43_add_noise_piu_di_45_e_none(operator):
    random.seed(67)
    df = pd.DataFrame({"t": [f"value {i}" for i in range(50)] + [None] * 50})
    nuovo = operator(df).add_noise("t", 100)
    assert (nuovo["t"].notna() == df["t"].notna()).all()
    assert (nuovo["t"].iloc[:50] != df["t"].iloc[:50]).sum() <= 50


@pytest.mark.blackbox
def test_ut44_introduce_noise_limiti_di_lunghezza(operator):
    random.seed(67)
    op = operator(pd.DataFrame())
    assert op._introduce_noise("a") == "a"
    for testo in ("ab", "teacher", "sixteen chars!!"):
        alterato = op._introduce_noise(testo)
        assert abs(len(alterato) - len(testo)) <= 3


@pytest.mark.blackbox
def test_ut45_operatori_riproducibili_con_stesso_seme(operator, dati_s2, monkeypatch):
    import importlib
    from types import SimpleNamespace
    modulo = importlib.import_module(operator.__module__)
    monkeypatch.setattr(modulo, "wordnet", SimpleNamespace(synsets=lambda parola: []))
    def esegui():
        random.seed(67); np.random.seed(67)
        op = operator(dati_s2)
        return [op.increment_decrement_feature("f"), op.scale_values("f"),
                op.category_flip("c"), op.replace_synonyms("t"), op.add_noise("t")]
    for a, b in zip(esegui(), esegui()):
        pd.testing.assert_frame_equal(a, b)
