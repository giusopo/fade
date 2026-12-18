"""Casi di regressione della parte C: da RG-01 a RG-04 (documento interno §4.5).

Realizzano l'oracolo di regressione basato sugli output di riferimento (TP
§3.4). La procedura di RG-02 esegue, in una sola copia isolata con results/
vuota, UC-01 sui quattro dataset reali di data/ (target di RE §4.4, etichetta
positiva 1, seme 67) e poi UC-02. La procedura gira una volta per modulo:
RG-02 ne verifica i conteggi, RG-03 (L1 valore per valore) e RG-04 (L2 invarianti) ne
confrontano gli output con quelli di riferimento in tests/baseline/.

Gli output di riferimento si generano solo su richiesta, con RG-02:

    FADE_GENERA_BASELINE=1 pytest tests/system/test_regressione.py

Senza la variabile nessun caso scrive nel repository di lavoro. I 146 dataset
trasformati occupano circa 200 MB: in tests/baseline/ ne restano nome, forma
e impronta SHA-256 con i fine riga normalizzati a LF (trasformati.csv), che
bastano al confronto. ambiente.json registra seme, Python, sistema e versioni
delle librerie con cui sono stati generati. Tutti e quattro i casi girano su
ogni PC con le librerie di requirements-lock.txt: RG-03 confronta i numeri
reali a meno degli errori di arrotondamento.
"""

import hashlib
import json
import os
import platform
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.regressione

RADICE_REPO = Path(__file__).resolve().parents[2]
BASELINE = RADICE_REPO / "tests" / "baseline"
SEME = int(os.environ.get("FADE_TEST_SEED", "67"))  # lo stesso dell'harness
GENERA = os.environ.get("FADE_GENERA_BASELINE") == "1"

# Risposte di UC-01 e oracolo di RG-02: righe di results_*.csv ed esperimenti.
DATASET = {
    "adult.csv": ("income", 4224, 32),
    "bank.csv": ("deposit", 7421, 41),
    "compas.csv": ("two_year_recid", 3500, 28),
    "diabetic.csv": ("readmitted", 8460, 45),
}
ESPERIMENTO = ["column", "mutation_type"]
FILE_UC02 = ("results.csv", "fade_analysis.csv", "symptom_sensitivity_results.csv")
COLONNE_ELENCO = ["dataset", "feature", "file", "righe", "colonne", "sha256"]
LIBRERIE = ("pandas", "numpy", "scipy", "scikit-learn", "statsmodels", "nltk")


def _info(esito):
    return f"\ncode={esito.returncode}\nstdout:\n{esito.stdout[-2500:]}\nstderr:\n{esito.stderr[-2500:]}"


def _sha256(dati):
    return hashlib.sha256(dati).hexdigest()


def _ordina(df, chiave):
    return df.sort_values(chiave).reset_index(drop=True)


def ambiente():
    """L'ambiente in cui girano FADE e i test (ambiente.json); RG-03 lo cita se fallisce."""
    return {
        "seme": SEME,
        "python": ".".join(platform.python_version_tuple()[:2]),
        "sistema": f"{platform.system()} {platform.machine()}",
        "librerie": {nome: version(nome) for nome in LIBRERIE},
    }


def dataset_pulito(radice, nome):
    """Colonne, righe e attributi numerici del dataset dopo la pulizia di
    UC-01: feature escluse da dataset_config.json e righe con NaN o «?»."""
    config = json.loads((radice / "src" / "config" / "dataset_config.json").read_text(encoding="utf-8"))
    escluse = config.get(nome, config.get("default", {})).get("ignore_features", [])
    df = pd.read_csv(radice / "data" / nome)
    df = df.drop(columns=[c for c in escluse if c in df.columns]).replace("?", pd.NA).dropna()
    numerici = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    return SimpleNamespace(colonne=list(df.columns), righe=len(df), numerici=numerici)


def descrivi_trasformato(nome, feature, percorso):
    """Voce di trasformati.csv più intestazione e impronta di ogni colonna (I4).

    L'impronta del file si calcola con i fine riga normalizzati a LF: pandas
    scrive il fine riga del sistema (CRLF su Windows, LF su Linux e macOS) e lo
    stesso dataset deve avere la stessa impronta su ogni PC."""
    df = pd.read_csv(percorso)
    contenuto = percorso.read_bytes().replace(b"\r\n", b"\n")
    return {
        "dataset": nome, "feature": feature, "file": percorso.name,
        "righe": len(df), "colonne": df.shape[1], "sha256": _sha256(contenuto),
        "intestazione": list(df.columns),
        "impronte": {c: _sha256(pd.util.hash_pandas_object(df[c], index=False).to_numpy().tobytes())
                     for c in df.columns},
    }


def leggi_output(file_risultati, cartella, trasformati):
    return SimpleNamespace(
        risultati={nome: pd.read_csv(f) for nome, f in file_risultati.items()},
        results=pd.read_csv(cartella / "results.csv"),
        analisi=pd.read_csv(cartella / "fade_analysis.csv"),
        sensibilita=pd.read_csv(cartella / "symptom_sensitivity_results.csv"),
        trasformati=trasformati,
    )


def _git(*argomenti):
    try:
        return subprocess.run(["git", *argomenti], cwd=RADICE_REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def salva_riferimento(procedura):
    """Scrive gli output della procedura in tests/baseline/ (RG-02)."""
    assert SEME == 67, "Gli output di riferimento si generano con il seme 67 (TP §3.4)"
    if BASELINE.exists():
        shutil.rmtree(BASELINE)
    BASELINE.mkdir(parents=True)
    for nome, esecuzione in procedura.uc01.items():
        shutil.copy2(esecuzione.risultati[0], BASELINE / f"results_{nome.removesuffix('.csv')}.csv")
    for f in FILE_UC02:
        shutil.copy2(procedura.results / f, BASELINE / f)
    procedura.elenco.to_csv(BASELINE / "trasformati.csv", index=False)
    metadati = {**ambiente(), "commit": _git("rev-parse", "HEAD"), "data": date.today().isoformat()}
    (BASELINE / "ambiente.json").write_text(json.dumps(metadati, indent=2) + "\n", encoding="utf-8")


# --- fixture ---------------------------------------------------------------

@pytest.fixture(scope="module")
def procedura(tmp_path_factory, fabbrica_copie, supporto_sistema):
    """Procedura di RG-02 sulla versione corrente, una volta per modulo."""
    Copia = supporto_sistema.Copia
    radice = fabbrica_copie(tmp_path_factory.mktemp("rg02") / "fade", con_results=False)
    uc01 = {}
    for nome, (target, _, _) in DATASET.items():
        copia = Copia(radice)  # impronta di results/ prima di questa esecuzione (I5)
        esito = copia.esegui_main(nome, target, "1")
        uc01[nome] = SimpleNamespace(copia=copia, esito=esito,
                                     risultati=copia.file_risultati_nuovi(nome),
                                     trasformati=copia.dataset_trasformati_nuovi())
    copia_uc02 = Copia(radice)
    uc02 = SimpleNamespace(copia=copia_uc02, esito=copia_uc02.esegui_analisi())

    descrizioni = [descrivi_trasformato(nome, feature, percorso)
                   for nome, esecuzione in uc01.items()
                   for (feature, _), percorso in sorted(esecuzione.trasformati.items())]
    elenco = pd.DataFrame([{k: d[k] for k in COLONNE_ELENCO} for d in descrizioni],
                          columns=COLONNE_ELENCO)
    yield SimpleNamespace(
        radice=radice, results=radice / "results", uc01=uc01, uc02=uc02,
        descrizioni=descrizioni, elenco=elenco,
        puliti={nome: dataset_pulito(radice, nome) for nome in DATASET},
    )
    shutil.rmtree(radice, ignore_errors=True)


@pytest.fixture(scope="module")
def uscite(procedura):
    """Output della procedura, letti come quelli di riferimento."""
    falliti = [nome for nome, e in procedura.uc01.items()
               if e.esito.returncode != 0 or len(e.risultati) != 1]
    if procedura.uc02.esito.returncode != 0:
        falliti.append("UC-02")
    if falliti:
        pytest.fail(f"La procedura di RG-02 non è terminata su {falliti}: vedere RG-02")
    return leggi_output({nome: e.risultati[0] for nome, e in procedura.uc01.items()},
                        procedura.results, procedura.elenco)


@pytest.fixture(scope="module")
def riferimento():
    """Output di riferimento in tests/baseline/ (generati da RG-02)."""
    attesi = [f"results_{nome.removesuffix('.csv')}.csv" for nome in DATASET]
    mancanti = [f for f in (*attesi, *FILE_UC02, "trasformati.csv", "ambiente.json")
                if not (BASELINE / f).is_file()]
    if mancanti:
        pytest.fail(f"Mancano gli output di riferimento {mancanti}: eseguire RG-02 "
                    "con FADE_GENERA_BASELINE=1")
    rif = leggi_output({nome: BASELINE / f"results_{nome.removesuffix('.csv')}.csv" for nome in DATASET},
                       BASELINE, pd.read_csv(BASELINE / "trasformati.csv",
                                             dtype={"feature": str, "sha256": str}))
    rif.ambiente = json.loads((BASELINE / "ambiente.json").read_text(encoding="utf-8"))
    return rif


# --- casi di test ----------------------------------------------------------

def test_rg01_riproducibilita_seme_fissato(nuova_copia):
    """RG-01: UC-01 su adult.csv, income, 1 in due copie con il seme 67 dà
    gli stessi output. È la precondizione di L1: se fallisce, RG-03 non ha
    senso e il testing si sospende."""
    copie = [nuova_copia(nome, con_results=False) for nome in ("rg01_a", "rg01_b")]
    with ThreadPoolExecutor(max_workers=2) as esecutore:
        esiti = list(esecutore.map(lambda c: c.esegui_main("adult.csv", "income", "1"), copie))
    for esito in esiti:
        assert esito.returncode == 0, _info(esito)

    risultati = [c.file_risultati_nuovi("adult.csv") for c in copie]
    assert [len(r) for r in risultati] == [1, 1], risultati
    assert len(pd.read_csv(risultati[0][0])) == 4224
    assert risultati[0][0].read_bytes() == risultati[1][0].read_bytes(), (
        "results_adult_*.csv diverso nelle due copie: l'esecuzione non è riproducibile")

    trasformati_a, trasformati_b = (c.dataset_trasformati_nuovi() for c in copie)
    assert len(trasformati_a) == 32
    assert sorted(trasformati_a) == sorted(trasformati_b)
    diversi = [nome for (feature, nome), p in trasformati_a.items()
               if p.read_bytes() != trasformati_b[(feature, nome)].read_bytes()]
    assert not diversi, f"Dataset trasformati diversi nelle due copie: {diversi}"
    for c in copie:
        c.verifica_i5()


def test_rg02_generazione(procedura):
    """RG-02: la procedura produce 23.605 righe in quattro results_*.csv,
    146 esperimenti e dataset trasformati in 56 cartelle feature_*, e i tre
    file di UC-02. Con FADE_GENERA_BASELINE=1 li salva in tests/baseline/."""
    for nome, (_, righe, esperimenti) in DATASET.items():
        esecuzione = procedura.uc01[nome]
        assert esecuzione.esito.returncode == 0, _info(esecuzione.esito)
        assert len(esecuzione.risultati) == 1, esecuzione.risultati
        df = pd.read_csv(esecuzione.risultati[0])
        assert len(df) == righe, nome
        assert df.groupby(ESPERIMENTO).ngroups == esperimenti, nome
        assert len(esecuzione.trasformati) == esperimenti, nome

    cartelle = [p for p in procedura.results.glob("feature_*") if p.is_dir()]
    assert len(cartelle) == 56
    assert len(procedura.elenco) == 146

    assert procedura.uc02.esito.returncode == 0, _info(procedura.uc02.esito)
    assert len(pd.read_csv(procedura.results / "results.csv")) == 23605
    assert len(pd.read_csv(procedura.results / "fade_analysis.csv")) == 146
    assert len(pd.read_csv(procedura.results / "symptom_sensitivity_results.csv")) == 13

    if GENERA:
        salva_riferimento(procedura)


def test_rg03_confronto_l1(uscite, riferimento, supporto_sistema):
    """RG-03: output uguali a quelli di riferimento, valore per valore.

    Chiavi, testi, interi e impronte dei dataset trasformati devono coincidere.
    I numeri reali si confrontano a meno degli errori di arrotondamento
    (rtol 1e-9, atol 1e-12): con le stesse librerie, processori diversi
    possono dare risultati diversi nell'ultima cifra, per esempio la Kurtosis
    di number_emergency in diabetic.csv (differenza di 6e-14). Se le librerie
    non sono quelle di ambiente.json, il messaggio d'errore lo segnala."""
    atteso = {k: riferimento.ambiente.get(k) for k in ("seme", "python", "librerie")}
    attuale = {k: ambiente()[k] for k in atteso}
    nota = "" if attuale == atteso else (
        f"\nLe librerie non sono quelle degli output di riferimento {atteso}; questo "
        f"ambiente è {attuale}: installare requirements-lock.txt.")
    chiave = supporto_sistema.chiave
    esperimento = ["Dataset", "Feature", "Mutation"]
    confronti = [
        *((uscite.risultati[nome], riferimento.risultati[nome], chiave, f"results_{nome}")
          for nome in DATASET),
        (uscite.trasformati, riferimento.trasformati, ["dataset", "file"], "dataset trasformati"),
        # results.csv: le stesse righe in qualunque ordine (RE §9).
        (uscite.results, riferimento.results, ["dataset", *chiave], "results.csv"),
        (uscite.analisi, riferimento.analisi, esperimento, "fade_analysis.csv"),
        (uscite.sensibilita, riferimento.sensibilita, ["Symptom"], "symptom_sensitivity_results.csv"),
    ]
    for uscita, rif, ordine, nome in confronti:
        try:
            pd.testing.assert_frame_equal(_ordina(uscita, ordine), _ordina(rif, ordine),
                                          check_exact=False, rtol=1e-9, atol=1e-12, obj=nome)
        except AssertionError as errore:
            raise AssertionError(f"{errore}{nota}") from None


def test_rg04_confronto_l2(procedura, uscite, riferimento, supporto_sistema):
    """RG-04: invarianti I1-I5 su ogni output; stessi esperimenti e stesse
    chiavi degli output di riferimento; pre_symptom_value uguale a quello di
    riferimento, a meno degli errori di arrotondamento (rtol 1e-9).

    Con il seme 67 dell'harness anche la Mutual Information degli attributi
    numerici è ripetibile, quindi si confrontano tutti i valori pre. L'eccezione
    per la Mutual Information resta solo in I3, dove descrive il comportamento
    attuale: dentro un'esecuzione il valore post si stima con lo stato
    successivo dei generatori casuali (RE §8.3, punto 1)."""
    chiave = supporto_sistema.chiave
    for nome in DATASET:
        df, pulito = uscite.risultati[nome], procedura.puliti[nome]

        # I1 Struttura.
        assert list(df.columns) == supporto_sistema.colonne, nome
        assert not df.duplicated(subset=chiave).any(), f"I1 violato in {nome}: chiavi duplicate"
        assert (df["is_sensitive"] == False).all(), nome  # noqa: E712
        assert (df["dataset"] == nome).all(), nome

        # I2 Baseline costante.
        pre_distinti = df.groupby(["sensitive_attr_analyzed", "symptom_name"])["pre_symptom_value"].nunique(dropna=False)
        assert (pre_distinti == 1).all(), f"I2 violato in {nome}:\n{pre_distinti[pre_distinti != 1]}"

        # I3 Diagonale.
        fuori = df[df["sensitive_attr_analyzed"] != df["column"]]
        mi_numerica = ((fuori["symptom_name"] == "Mutual Information")
                       & fuori["sensitive_attr_analyzed"].isin(pulito.numerici))
        da_controllare = fuori[~mi_numerica]
        uguali = ((da_controllare["post_symptom_value"] == da_controllare["pre_symptom_value"])
                  | (da_controllare["post_symptom_value"].isna() & da_controllare["pre_symptom_value"].isna()))
        assert uguali.all(), f"I3 violato in {nome}:\n{da_controllare[~uguali][chiave]}"

        # I4 Dataset trasformati: forma del dataset pulito; fuori dalla feature
        # mutata, ogni colonna è uguale in tutti i dataset della stessa esecuzione.
        descrizioni = [d for d in procedura.descrizioni if d["dataset"] == nome]
        for d in descrizioni:
            assert d["intestazione"] == pulito.colonne, d["file"]
            assert d["righe"] == pulito.righe, d["file"]
        for colonna in pulito.colonne:
            impronte = {d["impronte"][colonna] for d in descrizioni if d["feature"] != colonna}
            assert len(impronte) <= 1, f"I4 violato in {nome}: la colonna {colonna} cambia"

        # Stessi esperimenti e stesse chiavi degli output di riferimento.
        rif = riferimento.risultati[nome]
        assert (set(map(tuple, df[ESPERIMENTO].drop_duplicates().to_numpy()))
                == set(map(tuple, rif[ESPERIMENTO].drop_duplicates().to_numpy()))), nome
        assert set(map(tuple, df[chiave].to_numpy())) == set(map(tuple, rif[chiave].to_numpy())), nome

        # pre_symptom_value uguale a quello di riferimento.
        unione = df.merge(rif, on=chiave, suffixes=("", "_rif"))
        uguali = np.isclose(unione["pre_symptom_value"], unione["pre_symptom_value_rif"],
                            rtol=1e-9, atol=1e-12, equal_nan=True)
        assert uguali.all(), f"pre_symptom_value diverso in {nome}:\n{unione[~uguali][chiave]}"

    # I5 Garanzia minima: ogni esecuzione lascia intatti i file che trova in results/.
    for esecuzione in procedura.uc01.values():
        esecuzione.copia.verifica_i5()
    procedura.uc02.copia.verifica_i5()
