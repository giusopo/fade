"""Supporto ai test di sistema: copie nuove, esecuzione e invarianti I1-I5.

Ogni caso parte da una copia nuova del repository (TCS §4.1); FADE si esegue
in un processo separato con l'harness tests/run_seeded.py (seme 67). main.py
riceve le tre risposte da standard input; run_analysis_rq1.py si lancia
dalla radice della copia (TP §3.3).

La fixture risultati_uc02 costruisce i file di risultati dei casi di UC-02
secondo lo schema T(d, s) di TCS §2.2.
"""

import hashlib
import itertools
import os
import shutil
import site
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

HARNESS = Path(__file__).resolve().parent.parent / "run_seeded.py"

# Le 12 colonne di results_*.csv (RE §4.4).
COLONNE_RISULTATI = [
    "column", "dataset", "column_type", "mutation_type", "is_sensitive",
    "sensitive_attr_analyzed", "symptom_name", "pre_symptom_value",
    "post_symptom_value", "symptom_difference", "symptom_abs_difference",
    "symptom_percent_change",
]
CHIAVE_RIGA = ["column", "mutation_type", "sensitive_attr_analyzed", "symptom_name"]
OPERATORI = ("increment_decrement_feature", "scale_values", "category_flip",
             "replace_synonyms", "add_noise")


def impronta(cartella):
    """{percorso relativo: sha256} di tutti i file sotto cartella."""
    return {
        p.relative_to(cartella).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(cartella.rglob("*")) if p.is_file()
    }


class Copia:
    """Una copia nuova del repository, con le impronte di results/ prima dell'esecuzione."""

    def __init__(self, radice):
        self.radice = radice
        self.results = radice / "results"
        self.prima = impronta(self.results)

    # --- esecuzione ------------------------------------------------------

    def esegui(self, script, input_testo=None, env_extra=None):
        env = dict(os.environ)
        # Su Windows lo stdout rediretto userebbe cp1252 e i «✓» di main.py
        # solleverebbero UnicodeEncodeError; su Linux UTF-8 è già il default.
        env["PYTHONIOENCODING"] = "utf-8"
        # HOME può essere isolata nei test NLTK; mantieni raggiungibile il
        # site-packages utente dell'interprete usato dal processo figlio.
        env["PYTHONUSERBASE"] = site.getuserbase()
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, str(HARNESS), str(self.radice / script)],
            input=input_testo, capture_output=True, text=True, encoding="utf-8",
            cwd=self.radice, env=env, timeout=900,
        )

    def esegui_main(self, nome_file, target, etichetta, env_extra=None):
        """UC-01: risposte nell'ordine nome del file, target, etichetta positiva."""
        return self.esegui("src/main.py", f"{nome_file}\n{target}\n{etichetta}\n", env_extra)

    def esegui_analisi(self):
        """UC-02."""
        return self.esegui("src/statistical_analysis/run_analysis_rq1.py")

    # --- file prodotti ---------------------------------------------------

    def file_nuovi(self):
        dopo = {p.relative_to(self.results).as_posix()
                for p in self.results.rglob("*") if p.is_file()}
        return sorted(dopo - set(self.prima))

    def file_risultati_nuovi(self, nome_dataset):
        stem = nome_dataset.removesuffix(".csv")
        return [self.results / f for f in self.file_nuovi()
                if "/" not in f and f.startswith(f"results_{stem}_")]

    def dataset_trasformati_nuovi(self):
        """{(feature mutata, nome del file): percorso} dei transformed_*.csv nuovi."""
        trasformati = {}
        for f in self.file_nuovi():
            cartella, _, nome = f.rpartition("/")
            if cartella.startswith("feature_") and nome.startswith("transformed_"):
                # Export timestamps contain date, time and microseconds.
                feature = cartella.removeprefix("feature_").rsplit("_", 3)[0]
                trasformati[(feature, nome)] = self.results / f
        return trasformati

    # --- invarianti (TP §3.4) -------------------------------------------

    def verifica_i5(self):
        """I5: i file presenti in results/ prima dell'esecuzione restano identici."""
        dopo = impronta(self.results)
        cambiati = [f for f, h in self.prima.items() if dopo.get(f) != h]
        assert not cambiati, f"I5 violato, file modificati o rimossi: {cambiati[:10]}"

    def verifica_nessun_file_nuovo(self):
        assert self.file_nuovi() == [], f"File nuovi in results/: {self.file_nuovi()}"

    def verifica_i1_i4(self, nome_dataset, colonne_pulite, righe_pulite, attributi_numerici):
        """I1-I4 sugli output dell'esecuzione; restituisce il DataFrame dei risultati."""
        file_risultati = self.file_risultati_nuovi(nome_dataset)
        assert len(file_risultati) == 1, f"Attesi 1 results_*.csv, trovati {file_risultati}"
        df = pd.read_csv(file_risultati[0])

        # I1 Struttura.
        assert list(df.columns) == COLONNE_RISULTATI
        assert not df.duplicated(subset=CHIAVE_RIGA).any(), "I1: righe duplicate per la stessa chiave"
        assert (df["is_sensitive"] == False).all()  # noqa: E712
        assert (df["dataset"] == nome_dataset).all()

        # I2 Baseline costante.
        pre_distinti = df.groupby(["sensitive_attr_analyzed", "symptom_name"])["pre_symptom_value"].nunique()
        assert (pre_distinti == 1).all(), f"I2 violato: {pre_distinti[pre_distinti != 1]}"

        # I3 Diagonale.
        fuori_diagonale = df[df["sensitive_attr_analyzed"] != df["column"]]
        mi_numerica = ((fuori_diagonale["symptom_name"] == "Mutual Information")
                       & fuori_diagonale["sensitive_attr_analyzed"].isin(attributi_numerici))
        da_controllare = fuori_diagonale[~mi_numerica]
        diversi = da_controllare[da_controllare["post_symptom_value"] != da_controllare["pre_symptom_value"]]
        assert diversi.empty, f"I3 violato:\n{diversi[CHIAVE_RIGA]}"

        # I4 Dataset trasformati.
        trasformati = self.dataset_trasformati_nuovi()
        assert trasformati, "Nessun dataset trasformato"
        letti = {}
        for (feature, nome), percorso in trasformati.items():
            d = pd.read_csv(percorso)
            assert list(d.columns) == colonne_pulite, nome
            assert len(d) == righe_pulite, nome
            letti[(feature, nome)] = d
        for (fa, na), (fb, nb) in itertools.combinations(letti, 2):
            for c in colonne_pulite:
                if c not in (fa, fb):
                    assert letti[(fa, na)][c].equals(letti[(fb, nb)][c]), (
                        f"I4 violato: {na} e {nb} differiscono nella colonna {c}")
        return df


@pytest.fixture
def nuova_copia(tmp_path, fabbrica_copie):
    """Crea copie nuove del repository e le cancella a fine test (~260 MB l'una)."""
    create = []

    def _crea(nome="c", con_results=True):
        radice = fabbrica_copie(tmp_path / nome, con_results=con_results)
        create.append(radice)
        return Copia(radice)

    yield _crea
    for radice in create:
        shutil.rmtree(radice, ignore_errors=True)


@pytest.fixture(scope="session")
def supporto_sistema():
    """La classe Copia, le 12 colonne e la chiave di riga di results_*.csv.
    Servono alle fixture con scope più ampio di nuova_copia: i casi di
    regressione condividono un'esecuzione della procedura di RG-02."""
    return SimpleNamespace(Copia=Copia, colonne=COLONNE_RISULTATI, chiave=CHIAVE_RIGA)


# --- file di risultati di UC-02 (TCS §2.2) ---------------------------------

def riga_risultati(d, k, sintomo, pre, post):
    """Riga di <d>.csv per l'esperimento (c<k>, scale_values), che analizza la
    feature mutata. Differenze e Δ% seguono RE §6.4."""
    pre, post = float(pre), float(post)
    return {
        "column": f"c{k}",
        "dataset": f"{d}.csv",
        "column_type": "numeric",
        "mutation_type": "scale_values",
        "is_sensitive": False,
        "sensitive_attr_analyzed": f"c{k}",
        "symptom_name": sintomo,
        "pre_symptom_value": pre,
        "post_symptom_value": post,
        "symptom_difference": post - pre,
        "symptom_abs_difference": abs(post - pre),
        "symptom_percent_change": (post - pre) / pre * 100 if pre != 0 else 0.0,
    }


def tabella_risultati(righe):
    """DataFrame con le 12 colonne di results_*.csv, nell'ordine di RE §4.4."""
    return pd.DataFrame(righe, columns=COLONNE_RISULTATI)


def tabella_t(d, s):
    """Le 10 righe di T(d, s): per k = 1…5, S1 con pre 100 e post 100 + s·k,
    S2 con pre = post = 1. Con s = 10 la CFS di c<k> vale 5k."""
    righe = []
    for k in range(1, 6):
        righe.append(riga_risultati(d, k, "S1", 100, 100 + s * k))
        righe.append(riga_risultati(d, k, "S2", 1, 1))
    return tabella_risultati(righe)


def scrivi_risultati(tabella, cartella, d, timestamp="20260101_000000"):
    """Scrive tabella come results_<d>_<timestamp>.csv in cartella e ne
    restituisce il percorso."""
    percorso = Path(cartella) / f"results_{d}_{timestamp}.csv"
    tabella.to_csv(percorso, index=False)
    return percorso


@pytest.fixture(scope="session")
def risultati_uc02():
    """Costruttori dei file di risultati di UC-02: riga, tabella, t (lo schema
    T(d, s)) e scrivi. Con --import-mode=importlib i conftest non si importano
    per nome, quindi i test li ricevono da questa fixture."""
    return SimpleNamespace(riga=riga_risultati, tabella=tabella_risultati,
                           t=tabella_t, scrivi=scrivi_risultati)
