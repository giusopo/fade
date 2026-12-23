"""Casi del registry dei componenti (src/registry.py, CR-01): UT-51…UT-55."""

from abc import abstractmethod

import pytest


@pytest.fixture
def Interfaccia(importa):
    """Interfaccia minima, come quelle di operatori e sintomi."""
    class Interfaccia(importa("registry").Component):
        def __init__(self, **parametri):
            self.parametri = parametri

        @abstractmethod
        def esegui(self):
            """Metodo che ogni componente implementa."""
    return Interfaccia


@pytest.fixture
def componente(Interfaccia):
    """Crea classi concrete che implementano Interfaccia."""
    def _componente(nome, **attributi):
        return type(f"Componente_{nome}", (Interfaccia,), {"name": nome, "esegui": lambda self: nome, **attributi})
    return _componente


@pytest.fixture
def registro(importa, Interfaccia, tmp_path, monkeypatch):
    """Un registry il cui package è una cartella vuota, propria del caso."""
    package = f"componenti_{tmp_path.name}"
    (tmp_path / package).mkdir()
    monkeypatch.syspath_prepend(str(tmp_path))
    return importa("registry").Registry("componente", Interfaccia, package)


@pytest.mark.blackbox
def test_ut51_registrazione_e_nome_duplicato(registro, componente):
    """UT-51: il decoratore registra la classe e la restituisce; un nome già
    registrato è un errore e resta il primo componente."""
    primo = componente("a")

    assert registro.register(primo) is primo
    with pytest.raises(ValueError, match="'a' is already registered"):
        registro.register(componente("a"))

    assert registro.names() == ["a"]
    assert type(registro.create()[0]) is primo


@pytest.mark.blackbox
def test_ut52_registrazione_di_componenti_non_validi(registro, componente, Interfaccia):
    """UT-52: si registrano solo classi concrete dell'interfaccia, con un nome."""
    incompleto = type("Incompleto", (Interfaccia,), {"name": "incompleto"})
    for non_valido in (int, incompleto, componente("a")()):
        with pytest.raises(TypeError, match="does not implement Interfaccia"):
            registro.register(non_valido)
    with pytest.raises(ValueError, match="has no name"):
        registro.register(componente(""))

    assert registro.names() == []


@pytest.mark.blackbox
def test_ut53_ordine_di_esecuzione(registro, componente):
    """UT-53: prima i componenti con una posizione, poi gli altri per nome,
    qualunque sia l'ordine di registrazione."""
    for classe in (componente("z"), componente("b", order=20), componente("a"), componente("c", order=10)):
        registro.register(classe)

    assert registro.names() == ["c", "b", "a", "z"]


@pytest.mark.blackbox
def test_ut54_creazione_di_un_sottoinsieme_con_parametri(registro, componente):
    """UT-54: create rispetta l'ordine di esecuzione e non quello richiesto,
    passa i parametri per nome e rifiuta nomi sconosciuti e selezioni vuote."""
    for posizione, nome in enumerate(("a", "b", "c")):
        registro.register(componente(nome, order=posizione))

    creati = registro.create(["c", "a"], {"c": {"x": 1}, "b": {"x": 2}})

    assert [(c.name, c.parametri) for c in creati] == [("a", {}), ("c", {"x": 1})]
    assert [c.name for c in registro.create()] == ["a", "b", "c"]
    with pytest.raises(ValueError, match="Unknown componente: d. Available: a, b, c"):
        registro.create(["a", "d"])
    with pytest.raises(ValueError, match="Unknown componente: d"):
        registro.create(params={"d": {}})
    with pytest.raises(ValueError, match="at least one"):
        registro.create([])


@pytest.mark.blackbox
def test_ut55_componenti_di_fade(importa):
    """UT-55: i due registry contengono i 5 operatori e i 13 sintomi della
    baseline, con gli stessi nomi (S11) e nello stesso ordine, da cui dipende la
    sequenza delle estrazioni casuali."""
    assert importa("mutation.mutation_operator").operator_registry.names() == [
        "increment_decrement_feature", "scale_values", "category_flip", "replace_synonyms", "add_noise"]
    assert importa("analysis.symptom").symptom_registry.names() == [
        "Gini Index", "Shannon Entropy", "Simpson Diversity", "Imbalance Ratio", "Kurtosis", "Skewness",
        "Mutual Information", "Kendall Tau", "Data Statistical Parity", "Unprivileged Positive Probability",
        "Privileged Positive Probability", "Unprivileged Group Unbalance", "Privileged Group Unbalance"]
