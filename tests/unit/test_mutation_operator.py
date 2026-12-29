"""Casi degli operatori di mutazione (S2, src/mutation/): UT-36…UT-45, UT-56…UT-59
e UT-80…UT-81.

Da UT-36 a UT-45 gli oracoli sono quelli della baseline (RE §6.3); da CR-01 gli
operatori sono classi, create dal registry come fa la pipeline.
"""

import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

# I 5 operatori, ciascuno con una colonna di dati_s2 a cui si applica.
COLONNE = {
    "increment_decrement_feature": "f",
    "scale_values": "f",
    "category_flip": "c",
    "replace_synonyms": "t",
    "add_noise": "t",
}
OPERATORI = list(COLONNE)


@pytest.fixture
def crea(importa):
    """Crea un operatore dal registry, con i parametri dati."""
    registry = importa("mutation.mutation_operator").operator_registry

    def _crea(nome, **parametri):
        return registry.create([nome], {nome: parametri})[0]
    return _crea


@pytest.fixture
def dati_s2():
    return pd.DataFrame({
        "f": np.arange(100, dtype=float), "i": np.arange(100) * 3,
        "c": np.repeat(["a", "b", "c", "d"], 25),
        "t": [f"w{k} teacher" for k in range(100)], "one": ["x"] * 100,
        "y": np.arange(100) % 2,
    })


@pytest.fixture
def wordnet_finto(importa, monkeypatch):
    """WordNet ridotto: «teacher» ha due sinonimi, nessun'altra parola ne ha.

    Sostituisce il nome wordnet nel modulo di FADE, così i casi non dipendono
    dal corpus installato né dalla sua versione.
    """
    modulo = importa("mutation.operators.replace_synonyms")
    lemmi = [SimpleNamespace(name=lambda n=n: n) for n in ("instructor", "educator")]

    def synsets(parola):
        return [SimpleNamespace(lemmas=lambda: lemmi)] if parola == "teacher" else []

    monkeypatch.setattr(modulo, "wordnet", SimpleNamespace(synsets=synsets))
    return modulo


@pytest.mark.whitebox
def test_ut36_operatori_rifiutano_input_non_validi(crea, dati_s2):
    """UT-36, R25-R29: ValueError per ogni input non valido, con i messaggi di RE §6.3."""
    for nome in OPERATORI:
        with pytest.raises(ValueError, match="does not exist"):
            crea(nome).apply(dati_s2, "missing")
    for nome, parametri in (
        ("increment_decrement_feature", {"percentage": 101}),
        ("increment_decrement_feature", {"percentage": -1}),
        ("scale_values", {"percentage": 101}),
        ("replace_synonyms", {"row_percentage": 101}),
        ("replace_synonyms", {"word_percentage": -1}),
        ("add_noise", {"percentage": 101}),
    ):
        with pytest.raises(ValueError, match="between 0 and 100"):
            crea(nome, **parametri)
    for nome in ("increment_decrement_feature", "scale_values"):
        with pytest.raises(ValueError, match="not a numerical type"):
            crea(nome).apply(dati_s2, "c")
    with pytest.raises(ValueError, match="at least 2 categories"):
        crea("category_flip").apply(dati_s2, "one")


@pytest.mark.blackbox
def test_ut37_increment_decrement_float_20_percent(crea, dati_s2):
    """UT-37, CE20: da 1 a 20 righe cambiate, solo in f, |Δ| ≤ 5% del range.

    I valori non sono limitati a [min, max]: vicino ai bordi possono uscirne
    (RE §6.3 non prevede limiti).
    """
    random.seed(67); np.random.seed(67)
    originale = dati_s2.copy()
    nuovo = crea("increment_decrement_feature", percentage=20).apply(dati_s2, "f")
    cambiate = nuovo["f"] != originale["f"]
    assert 1 <= cambiate.sum() <= 20
    assert nuovo.drop(columns="f").equals(originale.drop(columns="f"))
    assert ((nuovo["f"] - originale["f"]).abs() <= 0.05 * 99 + 1e-9).all()
    assert nuovo["f"].dtype == originale["f"].dtype
    assert dati_s2.equals(originale)


@pytest.mark.blackbox
def test_ut38_increment_decrement_intero_preserva_tipo(crea, dati_s2):
    """UT-38, CE21: tipo intero, |Δ| < 5% del range + 1 (troncamento), al più 20 righe."""
    np.random.seed(67)
    nuovo = crea("increment_decrement_feature", percentage=20).apply(dati_s2, "i")
    assert pd.api.types.is_integer_dtype(nuovo["i"])
    assert (nuovo["i"] != dati_s2["i"]).sum() <= 20
    assert ((nuovo["i"] - dati_s2["i"]).abs() < 0.05 * 297 + 1).all()


@pytest.mark.blackbox
def test_ut39_scale_float_e_intero(crea, dati_s2):
    """UT-39, CE22, CE23: al più 20 righe, nuovo/vecchio in [0,8; 1,2], i resta intera.

    Per la colonna intera il valore è arrotondato, quindi il limite vale a
    meno di 0,5: 0,8·v − 0,5 ≤ nuovo ≤ 1,2·v + 0,5.
    """
    random.seed(67); np.random.seed(67)
    op = crea("scale_values", percentage=20)
    f = op.apply(dati_s2, "f")
    i = op.apply(dati_s2, "i")
    assert (f["f"] != dati_s2["f"]).sum() <= 20
    non_nulli = dati_s2["f"] != 0
    rapporto = f.loc[non_nulli, "f"] / dati_s2.loc[non_nulli, "f"]
    assert rapporto.between(0.8, 1.2).all()
    assert pd.api.types.is_integer_dtype(i["i"])
    assert (i["i"] != dati_s2["i"]).sum() <= 20
    assert i["i"].between(0.8 * dati_s2["i"] - 0.5, 1.2 * dati_s2["i"] + 0.5).all()


@pytest.mark.blackbox
def test_ut40_category_flip_con_valori_mancanti(crea, dati_s2, importa):
    """UT-40, CE24: valori tra le 4 categorie, almeno una riga cambiata,
    altre colonne invariate; con 10 mancanti nessuna eccezione.

    FADE applica gli operatori solo al dataset pulito: main.py chiama prima
    DataPreprocessor.clean_data_only, che elimina sempre le righe con valori
    mancanti. Il caso con i mancanti segue la stessa sequenza: le 10 righe
    vengono eliminate e il flip lavora sulle 90 restanti, senza produrre valori
    mancanti. Su dati non puliti
    category_flip userebbe il mancante come categoria di destinazione: è fuori
    dall'uso previsto e il caso non lo verifica: la classe CE25 (colonna con
    valori mancanti) non arriva all'operatore (DI §3.2).
    """
    random.seed(67)
    originale = dati_s2.copy()
    nuovo = crea("category_flip").apply(dati_s2, "c")
    assert set(nuovo["c"]) <= {"a", "b", "c", "d"}
    assert (nuovo["c"] != originale["c"]).sum() >= 1
    assert nuovo.drop(columns="c").equals(originale.drop(columns="c"))

    con_mancanti = dati_s2.copy()
    con_mancanti.loc[:9, "c"] = None
    pulito, _ = importa("data.preprocessor").DataPreprocessor().clean_data_only(con_mancanti)
    assert len(pulito) == 90 and pulito["c"].notna().all()
    random.seed(67)
    nuovo = crea("category_flip").apply(pulito, "c")
    assert nuovo.index.equals(pulito.index)
    assert nuovo["c"].notna().all()
    assert set(nuovo["c"]) <= {"a", "b", "c", "d"}
    assert (nuovo["c"] != pulito["c"]).sum() >= 1
    assert nuovo.drop(columns="c").equals(pulito.drop(columns="c"))


@pytest.mark.blackbox
def test_ut41_sinonimi_parole_senza_sinonimi_e_none(crea, dati_s2, wordnet_finto):
    """UT-41, CE26, CE27, CE28: da 1 a 10 righe cambiate, solo in t; «qzxv»
    invariata; None invariati."""
    random.seed(67); np.random.seed(67)
    originale = dati_s2.copy()
    op = crea("replace_synonyms", row_percentage=10, word_percentage=15)
    nuovo = op.apply(dati_s2, "t")
    cambiate = nuovo["t"] != originale["t"]
    assert 1 <= cambiate.sum() <= 10
    assert nuovo.drop(columns="t").equals(originale.drop(columns="t"))
    assert set(nuovo.loc[cambiate, "t"].str.split().str[1]) <= {"instructor", "educator"}
    assert op._synonym_replacement("qzxv") == "qzxv"
    soli_none = pd.DataFrame({"t": [None] * 100})
    assert op.apply(soli_none, "t")["t"].isna().all()


@pytest.mark.blackbox
def test_ut42_add_noise_fino_a_45_categorie(crea, dati_s2):
    """UT-42, CE29, CE31, VL12 (45 valori): al più 10 righe cambiate; ogni
    categoria diventa un solo valore rumoroso; i None restano None.

    «Un solo valore rumoroso» vale per le righe scelte: le altre righe della
    categoria restano originali. Le 4 categorie hanno due caratteri: con le
    lettere singole di dati_s2["c"] _introduce_noise non cambia niente (VL13)
    e il caso non verificherebbe nulla.
    """
    random.seed(67); np.random.seed(67)
    quattro = pd.DataFrame({"c": [f"v{k % 4}" for k in range(100)]})
    nuovo = crea("add_noise", percentage=10).apply(quattro, "c")
    cambiate = nuovo["c"] != quattro["c"]
    assert 1 <= cambiate.sum() <= 10
    assert (nuovo.loc[cambiate, "c"].groupby(quattro.loc[cambiate, "c"]).nunique() == 1).all()

    con_none = pd.DataFrame({"t": [None] * 50 + [f"v{k % 4}" for k in range(50)]})
    nuovo = crea("add_noise", percentage=100).apply(con_none, "t")
    assert nuovo["t"].iloc[:50].isna().all()
    assert (nuovo["t"].iloc[50:].groupby(con_none["t"].iloc[50:]).nunique() == 1).all()

    valori_45 = pd.DataFrame({"t": [f"val{k:02d}" for k in range(45)] * 2})
    nuovo = crea("add_noise", percentage=100).apply(valori_45, "t")
    assert (nuovo["t"].groupby(valori_45["t"]).nunique() == 1).all()


@pytest.mark.blackbox
def test_ut43_add_noise_piu_di_45_e_none(crea, dati_s2):
    """UT-43, CE30, CE31, VL12 (46 valori): al più 10 righe cambiate; i None
    restano None; con 46 valori distinti ogni riga riceve un rumore proprio."""
    random.seed(67); np.random.seed(67)
    nuovo = crea("add_noise", percentage=10).apply(dati_s2, "t")
    assert (nuovo["t"] != dati_s2["t"]).sum() <= 10

    con_none = pd.DataFrame({"t": [f"value {k}" for k in range(50)] + [None] * 50})
    nuovo = crea("add_noise", percentage=100).apply(con_none, "t")
    assert nuovo["t"].iloc[50:].isna().all()

    valori_46 = pd.DataFrame({"t": [f"val{k:02d}" for k in range(46)] * 2})
    nuovo = crea("add_noise", percentage=100).apply(valori_46, "t")
    assert (nuovo["t"].groupby(valori_46["t"]).nunique() > 1).any()


@pytest.mark.blackbox
def test_ut44_introduce_noise_limiti_di_lunghezza(crea):
    """UT-44, VL13, VL14, CE32: «a» invariata; lunghezza diversa al più di 3."""
    random.seed(67)
    op = crea("add_noise")
    assert op._introduce_noise("a") == "a"
    for testo in ("ab", "teacher", "sixteen chars!!!"):
        alterato = op._introduce_noise(testo)
        assert abs(len(alterato) - len(testo)) <= 3


@pytest.mark.blackbox
def test_ut45_operatori_riproducibili_con_stesso_seme(crea, dati_s2, wordnet_finto):
    """UT-45, CE33: due chiamate con lo stesso seme danno DataFrame identici."""
    def esegui():
        random.seed(67); np.random.seed(67)
        return [crea(nome).apply(dati_s2, colonna) for nome, colonna in COLONNE.items()]
    for a, b in zip(esegui(), esegui()):
        pd.testing.assert_frame_equal(a, b)


# --- parametri configurabili (CR-01) -------------------------------------------

@pytest.mark.blackbox
def test_ut56_parametri_predefiniti_uguali_alla_baseline(crea):
    """UT-56, CR-01: senza configurazione valgono i valori della baseline (RE §6.3)."""
    assert {nome: crea(nome).params for nome in OPERATORI} == {
        "increment_decrement_feature": {"percentage": 20, "range_percentage": 5},
        "scale_values": {"percentage": 20, "min_factor": 0.8, "max_factor": 1.2},
        "category_flip": {"percentage": 15},
        "replace_synonyms": {"row_percentage": 10, "word_percentage": 15},
        "add_noise": {"percentage": 10, "max_categories": 45, "max_operations": 3},
    }


@pytest.mark.blackbox
@pytest.mark.parametrize("nome, parametri, messaggio", [
    pytest.param("scale_values", {"percentuale": 10}, "Unknown parameters", id="nome-sconosciuto"),
    pytest.param("category_flip", {"percentage": "15"}, "must be a number", id="testo"),
    pytest.param("category_flip", {"percentage": True}, "must be a number", id="booleano"),
    pytest.param("category_flip", {"percentage": float("nan")}, "between 0 and 100", id="nan"),
    pytest.param("increment_decrement_feature", {"range_percentage": 101}, "between 0 and 100", id="range"),
    pytest.param("scale_values", {"min_factor": 1.5}, "max_factor must be", id="fattori-invertiti"),
    pytest.param("add_noise", {"max_categories": 4.5}, "must be an integer", id="categorie-non-intere"),
    pytest.param("add_noise", {"max_operations": 0}, "must be an integer between 1", id="nessuna-operazione"),
])
def test_ut57_parametri_non_validi(crea, nome, parametri, messaggio):
    """UT-57, CR-01: un parametro sconosciuto o non valido è rifiutato alla
    creazione dell'operatore, prima di eseguire esperimenti."""
    with pytest.raises(ValueError, match=messaggio):
        crea(nome, **parametri)


@pytest.mark.blackbox
def test_ut58_i_parametri_cambiano_la_mutazione(crea, dati_s2, wordnet_finto):
    """UT-58, CR-01: ogni parametro ha effetto; i valori estremi rendono
    esatti quasi tutti gli oracoli."""
    random.seed(67); np.random.seed(67)

    def muta(nome, colonna, **parametri):
        return crea(nome, **parametri).apply(dati_s2, colonna)[colonna]

    f, c, t = dati_s2["f"], dati_s2["c"], dati_s2["t"]
    assert muta("increment_decrement_feature", "f", percentage=0).equals(f)
    assert muta("increment_decrement_feature", "f", percentage=100, range_percentage=0).equals(f)
    assert muta("scale_values", "f", percentage=100, min_factor=2, max_factor=2).equals(f * 2)
    # Con lo 0% resta il minimo di una riga per categoria (RE §6.3).
    assert 1 <= (muta("category_flip", "c", percentage=0) != c).sum() <= 4
    assert (muta("category_flip", "c", percentage=100) != c).sum() > 15
    assert muta("replace_synonyms", "t", row_percentage=0).equals(t)
    # «w0 teacher»: con il 100% delle parole cambia sempre «teacher», l'unica con sinonimi.
    assert (muta("replace_synonyms", "t", row_percentage=100, word_percentage=100) != t).all()
    assert muta("add_noise", "t", percentage=0).equals(t)
    una_operazione = muta("add_noise", "t", percentage=100, max_operations=1)
    assert ((una_operazione.str.len() - t.str.len()).abs() <= 1).all()

    # Due categorie: con max_categories=1 la colonna è testo libero e ogni riga ha un suo rumore.
    due = pd.DataFrame({"c": ["teacher", "farmer"] * 50})
    per_categoria = crea("add_noise", percentage=100).apply(due, "c")["c"]
    per_riga = crea("add_noise", percentage=100, max_categories=1).apply(due, "c")["c"]
    assert (per_categoria.groupby(due["c"]).nunique() == 1).all()
    assert (per_riga.groupby(due["c"]).nunique() > 1).all()


@pytest.mark.blackbox
@pytest.mark.parametrize("nome", OPERATORI)
def test_ut59_apply_non_modifica_il_dataset(crea, dati_s2, wordnet_finto, nome):
    """UT-59, CR-01: apply restituisce un nuovo DataFrame; quello in ingresso
    e le colonne non mutate restano uguali."""
    originale = dati_s2.copy()
    colonna = COLONNE[nome]
    nuovo = crea(nome).apply(dati_s2, colonna)
    assert nuovo is not dati_s2
    pd.testing.assert_frame_equal(dati_s2, originale)
    pd.testing.assert_frame_equal(nuovo.drop(columns=colonna), originale.drop(columns=colonna))


@pytest.mark.whitebox
def test_ut80_select_rows_usa_il_generatore_di_apply(importa, dati_s2):
    """UT-80, CR-02: un operatore scritto come nel README, che chiama
    _select_rows senza passare un generatore, dipende solo da quello ricevuto
    da apply. È la condizione perché il seed governi anche i nuovi operatori."""
    base = importa("mutation.mutation_operator").NumericOperator

    class ShiftValues(base):  # non registrato: il registry resta con 5 operatori
        name = "shift_values"
        default_params = {"percentage": 20, "amount": 1}

        def _mutate(self, df, column):
            rows = self._select_rows(df, self.params["percentage"])
            df.loc[rows, column] += self.params["amount"]
            return rows

    def muta(seme):
        return ShiftValues().apply(dati_s2, "f", np.random.default_rng(seme))["f"]

    assert (muta(67) != dati_s2["f"]).sum() == 20
    assert muta(67).equals(muta(67))
    assert not muta(67).equals(muta(68))


@pytest.mark.blackbox
def test_ut81_apply_senza_generatore(crea, dati_s2):
    """UT-81, CR-02: senza generatore apply ne deriva uno da numpy.random. Due
    chiamate danno mutazioni diverse; fissando il seme globale si ripetono."""
    operatore = crea("scale_values")

    def due_mutazioni():
        np.random.seed(67)
        return [operatore.apply(dati_s2, "f")["f"] for _ in range(2)]

    prima, seconda = due_mutazioni()
    assert not prima.equals(seconda)
    ripetute = due_mutazioni()
    assert prima.equals(ripetute[0]) and seconda.equals(ripetute[1])
