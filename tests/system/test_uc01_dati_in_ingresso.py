"""Casi di sistema di UC-01 sui dati in ingresso (TCS §4.2), parte A.

TC-S01…TC-S05, TC-S08, TC-S09 e TC-S12. Ogni caso parte da una copia nuova
del repository e verifica I5; i casi che producono risultati verificano anche
I1-I4 (TCS §4.1, TP §3.4).
"""

import re

import pandas as pd
import pytest

OPERATORI_NUMERICI = {"increment_decrement_feature", "scale_values"}
OPERATORI_NON_NUMERICI = {"category_flip", "replace_synonyms", "add_noise"}


def ultima_riga(testo):
    righe = [r for r in testo.strip().splitlines() if r.strip()]
    return righe[-1] if righe else ""


def descrivi(esito):
    """Testo da allegare alle asserzioni: aiuta a capire un fallimento."""
    return f"\n--- codice {esito.returncode}\n--- stdout\n{esito.stdout[-3000:]}\n--- stderr\n{esito.stderr[-3000:]}"


# --- Errori prima degli esperimenti -------------------------------------------

@pytest.mark.parametrize("nome_file, messaggio", [
    pytest.param("missing.csv",
                 r"Error loading dataset: The file .*missing\.csv does not exist\.",
                 id="TC-S01-NF2-file-assente"),
    pytest.param("empty.csv",
                 r"Error loading dataset: Error while loading the CSV file: ",
                 id="TC-S02-NF3-file-vuoto"),
])
def test_tc_s01_s02_errore_di_caricamento(nuova_copia, nome_file, messaggio):
    """TC-S01 (NF2) e TC-S02 (NF3): errore gestito, codice 1, nessun file nuovo."""
    copia = nuova_copia()

    esito = copia.esegui_main(nome_file, "y", "1")

    assert re.search(messaggio, esito.stdout), descrivi(esito)
    assert esito.returncode == 1, descrivi(esito)
    copia.verifica_nessun_file_nuovo()
    copia.verifica_i5()


@pytest.mark.parametrize("nome_file, target, eccezione", [
    pytest.param("header_only.csv", "y",
                 "ValueError: Input DataFrame is empty",
                 id="TC-S03-RW3-solo-intestazione"),
    pytest.param("all_missing.csv", "y",
                 "ValueError: All rows contained missing values. Dataset is empty after preprocessing.",
                 id="TC-S04-RW4-nessuna-riga-completa"),
    pytest.param("mini.csv", "id",
                 "ValueError: The target attribute 'id' does not exist in the dataset.",
                 id="TC-S05-TG2-target-escluso"),
])
def test_tc_s03_s04_s05_eccezione_non_gestita(nuova_copia, nome_file, target, eccezione):
    """TC-S03 (RW3), TC-S04 (RW4) e TC-S05 (TG2): ValueError non gestito, codice 1."""
    copia = nuova_copia()

    esito = copia.esegui_main(nome_file, target, "1")

    assert "Traceback" in esito.stderr, descrivi(esito)
    assert ultima_riga(esito.stderr) == eccezione, descrivi(esito)
    assert esito.returncode == 1, descrivi(esito)
    if target == "id":
        # TC-S05: il target non c'è perché la configurazione ha escluso id (CF1).
        assert "Dropping ignored features for mini.csv: ['id']" in esito.stdout, descrivi(esito)
    copia.verifica_nessun_file_nuovo()
    copia.verifica_i5()


# --- Esecuzioni che producono risultati ---------------------------------------

def test_tc_s08_nessuna_voce_solo_numeriche(nuova_copia):
    """TC-S08 (CF2, FT2): mini_num.csv non ha una voce di configurazione."""
    copia = nuova_copia()

    esito = copia.esegui_main("mini_num.csv", "y", "1")

    assert esito.returncode == 0, descrivi(esito)
    assert "Dropping" not in esito.stdout
    assert "60 rows and 3 columns" in esito.stdout, descrivi(esito)
    df = copia.verifica_i1_i4("mini_num.csv", ["age", "grade", "y"], 60,
                              attributi_numerici={"age", "grade"})
    # 2 feature × 2 operatori = 4 esperimenti × 2 attributi × 13 sintomi.
    assert len(df) == 104
    assert set(df["mutation_type"]) == OPERATORI_NUMERICI
    assert {op for (_, nome) in copia.dataset_trasformati_nuovi()
            for op in OPERATORI_NUMERICI | OPERATORI_NON_NUMERICI
            if nome.endswith(f"_{op}.csv")} == OPERATORI_NUMERICI
    copia.verifica_i5()


def test_tc_s09_configurazione_non_valida_solo_non_numeriche(nuova_copia):
    """TC-S09 (CF3, FT3): dataset_config.json non è un JSON valido."""
    copia = nuova_copia()
    config = copia.radice / "src" / "config" / "dataset_config.json"
    config.write_text('{"default": {"ignore_features": [', encoding="utf-8")

    esito = copia.esegui_main("mini_cat.csv", "y", "1")

    assert esito.returncode == 0, descrivi(esito)
    assert "Warning: Could not load dataset config. Using defaults." in esito.stdout, descrivi(esito)
    df = copia.verifica_i1_i4("mini_cat.csv", ["color", "job", "y"], 60,
                              attributi_numerici=set())
    # 2 feature × 3 operatori = 6 esperimenti × 2 attributi × 10 sintomi.
    assert len(df) == 120
    assert set(df["mutation_type"]) == OPERATORI_NON_NUMERICI
    copia.verifica_i5()


def test_tc_s12_etichetta_non_intera(nuova_copia):
    """TC-S12 (come TC-S07, con PL3): etichetta «abc», vale 1.

    L'oracolo è l'esecuzione di TC-S07 (mini.csv, y, 1) in un'altra copia con
    lo stesso seme: risultati e dataset trasformati hanno lo stesso contenuto.
    """
    copia = nuova_copia("s12")
    riferimento = nuova_copia("s07")

    esito = copia.esegui_main("mini.csv", "y", "abc")
    esito_rif = riferimento.esegui_main("mini.csv", "y", "1")

    assert esito.returncode == 0, descrivi(esito)
    assert esito_rif.returncode == 0, descrivi(esito_rif)
    assert "Invalid input for positive label. Using default: 1" in esito.stdout, descrivi(esito)

    colonne = ["age", "grade", "color", "job", "y"]
    df = copia.verifica_i1_i4("mini.csv", colonne, 60, attributi_numerici={"age", "grade"})
    df_rif = pd.read_csv(riferimento.file_risultati_nuovi("mini.csv")[0])
    pd.testing.assert_frame_equal(df, df_rif, check_exact=True)

    trasformati = copia.dataset_trasformati_nuovi()
    trasformati_rif = riferimento.dataset_trasformati_nuovi()
    assert sorted(trasformati) == sorted(trasformati_rif)
    diversi = [chiave for chiave in trasformati
               if trasformati[chiave].read_bytes() != trasformati_rif[chiave].read_bytes()]
    assert not diversi, f"Dataset trasformati con contenuto diverso: {diversi}"

    copia.verifica_i5()
    riferimento.verifica_i5()
