"""Casi di sistema della parte C: TC-S06, S07, S10, S11, S13 e S14."""

import re
import sys

import pandas as pd
import pytest

def _info(esito):
    return f"\ncode={esito.returncode}\nstdout:\n{esito.stdout[-2500:]}\nstderr:\n{esito.stderr[-2500:]}"


def test_tc_s06_nessuna_feature_da_mutare(nuova_copia):
    copia = nuova_copia()
    esito = copia.esegui_main("only_y.csv", "y", "1")
    assert esito.returncode == 0, _info(esito)
    assert "No results to export (analysis might have failed or found no applicable operations)." in esito.stdout
    copia.verifica_nessun_file_nuovo()
    copia.verifica_i5()


def test_tc_s07_flusso_completo_mini(nuova_copia):
    copia = nuova_copia()
    esito = copia.esegui_main("mini.csv", "y", "1")
    assert esito.returncode == 0, _info(esito)
    assert "Dropping ignored features for mini.csv: ['id']" in esito.stdout
    assert "60 rows and 5 columns" in esito.stdout
    df = copia.verifica_i1_i4("mini.csv", ["age", "grade", "color", "job", "y"], 60,
                              attributi_numerici={"age", "grade"})
    assert len(df) == 460
    assert set(df["column_type"]) == {"numeric", "categorical"}
    # La copia contiene output versionati: contiamo solo quelli prodotti qui.
    trasformati = copia.dataset_trasformati_nuovi()
    assert len({p.parent for p in trasformati.values()}) == 4
    assert len(trasformati) == 10
    copia.verifica_i5()


def test_tc_s10_errore_su_un_operatore_non_interrompe_flusso(nuova_copia):
    copia = nuova_copia()
    # Sostituisce WordNet con un corpus vuoto: il caso verifica l'errore di
    # category_flip, senza dipendere da download o corpus installato localmente.
    import os
    fake_nltk = copia.radice / "fake_nltk"
    fake_nltk.mkdir()
    (fake_nltk / "sitecustomize.py").write_text(
        "import nltk\n"
        "nltk.download = lambda *args, **kwargs: True\n"
        "import nltk.corpus\n"
        "from types import SimpleNamespace\n"
        "nltk.corpus.wordnet = SimpleNamespace(synsets=lambda word: [])\n",
        encoding="utf-8",
    )
    path_python = str(fake_nltk) + os.pathsep + os.environ.get("PYTHONPATH", "")
    esito = copia.esegui_main("mini_one.csv", "y", "1", {"PYTHONPATH": path_python})
    assert esito.returncode == 0, _info(esito)
    assert "Error applying category_flip to 'const': Feature const must have at least 2 categories for flipping." in esito.stdout
    assert "Total mutations applied: 5" in esito.stdout
    risultati = copia.file_risultati_nuovi("mini_one.csv")
    assert len(risultati) == 1
    df = pd.read_csv(risultati[0])
    assert len(df) == 75
    assert not ((df["column"] == "const") & (df["mutation_type"] == "category_flip")).any()
    copia.verifica_i5()


# TP §4 esclude da Windows i casi che simulano l'assenza del corpus WordNet:
# NLTK può cercarlo anche in %APPDATA%\nltk_data.
@pytest.mark.skipif(sys.platform == "win32",
                    reason="TP §4: l'assenza di WordNet si simula solo su Linux")
def test_tc_s11_wordnet_non_disponibile(nuova_copia, monkeypatch, tmp_path):
    copia = nuova_copia()
    home = tmp_path / "home"
    nltk_data = tmp_path / "nltk"
    home.mkdir(); nltk_data.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("NLTK_DATA", str(nltk_data))
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    esito = copia.esegui_main("mini_cat.csv", "y", "1")
    assert esito.returncode == 0, _info(esito)
    assert esito.stdout.count("Error applying replace_synonyms") == 2, _info(esito)
    testo = re.sub(r"\x1b\[[0-9;]*m", "", esito.stdout + esito.stderr)
    assert "Resource wordnet not found" in testo
    risultati = copia.file_risultati_nuovi("mini_cat.csv")
    assert len(risultati) == 1
    df = pd.read_csv(risultati[0])
    assert len(df) == 80
    assert "replace_synonyms" not in set(df["mutation_type"])
    copia.verifica_i5()


def test_tc_s13_etichetta_assente_caratterizza_pr01(nuova_copia):
    copia = nuova_copia("s13")
    riferimento = nuova_copia("s07")
    esito = copia.esegui_main("mini.csv", "y", "7")
    rif = riferimento.esegui_main("mini.csv", "y", "1")
    assert esito.returncode == rif.returncode == 0, _info(esito)
    df = copia.verifica_i1_i4("mini.csv", ["age", "grade", "color", "job", "y"], 60,
                              attributi_numerici={"age", "grade"})
    df_rif = pd.read_csv(riferimento.file_risultati_nuovi("mini.csv")[0])
    pd.testing.assert_frame_equal(df, df_rif, check_exact=True)
    out = copia.dataset_trasformati_nuovi(); out_rif = riferimento.dataset_trasformati_nuovi()
    assert sorted(out) == sorted(out_rif)
    assert all(out[k].read_bytes() == out_rif[k].read_bytes() for k in out)
    copia.verifica_i5(); riferimento.verifica_i5()


def test_tc_s14_target_1_2_upp_ppp_sono_medie(nuova_copia):
    copia = nuova_copia()
    esito = copia.esegui_main("mini_y12.csv", "y", "1")
    assert esito.returncode == 0, _info(esito)
    file_ris = copia.file_risultati_nuovi("mini_y12.csv")
    assert len(file_ris) == 1
    df = pd.read_csv(file_ris[0])
    gruppi = df[df["symptom_name"].isin([
        "Unprivileged Positive Probability", "Privileged Positive Probability"
    ])]
    assert len(gruppi) > 0
    assert gruppi["pre_symptom_value"].between(1, 2).all()
    copia.verifica_i5()
