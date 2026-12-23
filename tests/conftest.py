"""Fixture comuni: la copia isolata del repository (TP §3.1, §3.3).

Nessun test importa FADE dal repository di lavoro né ci scrive: ogni test
lavora su una copia di src/, data/ e results/ in una cartella temporanea.
Nella copia data/ contiene anche i dataset sintetici di tests/data/ e
dataset_config.json ha in più la voce «mini.csv», che esclude id (TCS §2.1).
"""

import importlib
import json
import shutil
import sys
from pathlib import Path

import pytest

RADICE_REPO = Path(__file__).resolve().parent.parent
DATI_TEST = RADICE_REPO / "tests" / "data"

# Package e moduli di primo livello di src/: si importano come in main.py
# (from data.loader import load_dataset).
PACKAGE_FADE = ("data", "analysis", "mutation", "utils", "statistical_analysis",
                "registry", "pipeline", "main")

# Ordine di esecuzione di TP §3.4: unità, integrazione, sistema e, per ultimo,
# il confronto con gli output di riferimento (marker regressione).
LIVELLI = ("unit", "integration", "system")


def pytest_collection_modifyitems(items):
    """Esegue i test nell'ordine di TP §3.4. L'ordinamento è stabile: dentro
    ogni livello resta l'ordine in cui pytest raccoglie i test."""
    def livello(item):
        if item.get_closest_marker("regressione"):
            return len(LIVELLI)
        try:
            cartella = item.path.resolve().relative_to(RADICE_REPO / "tests").parts[0]
        except ValueError:
            return len(LIVELLI)
        return LIVELLI.index(cartella) if cartella in LIVELLI else len(LIVELLI)

    items.sort(key=livello)


def crea_copia_isolata(destinazione, con_results=True):
    """Copia src/, data/ e results/ in destinazione e restituisce la radice.

    con_results=False crea results/ vuota (casi di UC-02, TCS §4.1).
    """
    radice = Path(destinazione)
    ignora = shutil.ignore_patterns("__pycache__")
    shutil.copytree(RADICE_REPO / "src", radice / "src", ignore=ignora)
    shutil.copytree(RADICE_REPO / "data", radice / "data", ignore=ignora)
    if con_results:
        shutil.copytree(RADICE_REPO / "results", radice / "results", ignore=ignora)
    else:
        (radice / "results").mkdir()

    sintetici = sorted(DATI_TEST.glob("*.csv"))
    if not sintetici:
        pytest.fail("Mancano i dataset sintetici: eseguire tests/data/genera_dataset.py")
    for f in sintetici:
        shutil.copy2(f, radice / "data" / f.name)

    config = radice / "src" / "config" / "dataset_config.json"
    voci = json.loads(config.read_text(encoding="utf-8"))
    voci["mini.csv"] = {"ignore_features": ["id"]}
    config.write_text(json.dumps(voci, indent=4), encoding="utf-8")
    return radice


def _moduli_della_copia(radice):
    """Nomi dei moduli in sys.modules caricati da radice (anche namespace package)."""
    nomi = []
    for nome, modulo in list(sys.modules.items()):
        percorsi = [getattr(modulo, "__file__", None)] + list(getattr(modulo, "__path__", []) or [])
        if any(p and Path(p).resolve().is_relative_to(radice) for p in percorsi):
            nomi.append(nome)
    return nomi


@pytest.fixture(scope="session")
def copia_isolata(tmp_path_factory):
    """Copia isolata per i test di unità e di integrazione (una per sessione).

    Mette la src/ della copia in testa a sys.path; alla fine la toglie,
    scarica i moduli importati dalla copia e cancella la copia.
    """
    gia_importati = [n for n in PACKAGE_FADE if n in sys.modules]
    assert not gia_importati, f"Moduli di FADE importati fuori dalla copia: {gia_importati}"

    radice = crea_copia_isolata(tmp_path_factory.mktemp("copia") / "fade").resolve()
    src = str(radice / "src")
    sys.path.insert(0, src)
    yield radice
    sys.path.remove(src)
    for nome in _moduli_della_copia(radice):
        del sys.modules[nome]
    shutil.rmtree(radice, ignore_errors=True)


@pytest.fixture(scope="session")
def fabbrica_copie():
    """crea_copia_isolata, per i conftest delle sottocartelle (con
    --import-mode=importlib questo modulo non si importa per nome)."""
    return crea_copia_isolata


@pytest.fixture(scope="session")
def importa(copia_isolata):
    """Importa un modulo di FADE e verifica che venga dalla copia isolata."""
    def _importa(nome):
        modulo = importlib.import_module(nome)
        assert Path(modulo.__file__).resolve().is_relative_to(copia_isolata), (
            f"{nome} importato da {modulo.__file__}, fuori dalla copia isolata")
        return modulo
    return _importa
