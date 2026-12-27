"""Casi di sistema della parte C: TC-S06, S07, S10, S11, S13 e S14."""

import os
import re

import pandas as pd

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
    tipi = {c: sorted(set(t)) for c, t in df.groupby("column")["column_type"]}
    assert tipi == {"age": ["numeric"], "grade": ["numeric"],
                    "color": ["categorical"], "job": ["categorical"]}
    # La copia contiene output versionati: contiamo solo quelli prodotti qui.
    trasformati = copia.dataset_trasformati_nuovi()
    assert len({p.parent for p in trasformati.values()}) == 4
    numerici = ("increment_decrement_feature", "scale_values")
    non_numerici = ("category_flip", "replace_synonyms", "add_noise")
    attesi = {(f, f"transformed_mini_{f}_{op}.csv")
              for f, ops in (("age", numerici), ("grade", numerici),
                             ("color", non_numerici), ("job", non_numerici))
              for op in ops}
    assert set(trasformati) == attesi
    copia.verifica_i5()


def test_tc_s10_errore_su_un_operatore_non_interrompe_flusso(nuova_copia):
    copia = nuova_copia()
    # Test frame con WN1: WordNet è nella cache di NLTK (TCS §4.1), come negli
    # altri casi di UC-01 tranne TC-S11.
    esito = copia.esegui_main("mini_one.csv", "y", "1")
    assert esito.returncode == 0, _info(esito)
    assert "Error applying category_flip to 'const': Feature const must have at least 2 categories for flipping." in esito.stdout
    assert "Total mutations applied: 5" in esito.stdout
    df = copia.verifica_i1_i4("mini_one.csv", ["color", "const", "y"], 60, attributi_numerici=set())
    assert len(df) == 75
    assert not ((df["column"] == "const") & (df["mutation_type"] == "category_flip")).any()
    # 5 esperimenti × (10 sintomi per color + 5 per const): per const i gruppi
    # non si inferiscono e i sintomi che li richiedono sono None, quindi esclusi.
    per_attributo = df.groupby(["column", "mutation_type", "sensitive_attr_analyzed"]).size()
    assert (per_attributo.xs("const", level="sensitive_attr_analyzed") == 5).all()
    assert (per_attributo.xs("color", level="sensitive_attr_analyzed") == 10).all()
    copia.verifica_i5()


def test_tc_s11_wordnet_non_disponibile(nuova_copia, tmp_path):
    """TC-S11, WN2: corpus assente e rete non raggiungibile.

    Il corpus si nasconde al solo processo di FADE (TP §4), allo stesso modo
    su Windows, Linux e macOS:
    - HOME, USERPROFILE, APPDATA e NLTK_DATA puntano a cartelle vuote: NLTK non
      legge e non scrive nella cache dell'utente;
    - un sitecustomize.py, che Python carica all'avvio del processo, lascia
      nel percorso di ricerca di NLTK solo la cartella vuota, così non si trova
      nemmeno un corpus installato per tutto il sistema (/usr/share/nltk_data,
      C:\\nltk_data, la cartella del venv), e punta il server di download di
      NLTK a una porta locale chiusa: il download all'import di FADE fallisce.
    """
    copia = nuova_copia()
    vuota = tmp_path / "vuota"
    nltk_data = vuota / "nltk_data"
    nltk_data.mkdir(parents=True)
    avvio = tmp_path / "avvio"
    avvio.mkdir()
    (avvio / "sitecustomize.py").write_text(
        "import nltk\n"
        "import nltk.downloader\n"
        f"nltk.data.path[:] = [{str(nltk_data)!r}]\n"
        "nltk.downloader._downloader._url = 'http://127.0.0.1:9/index.xml'\n",
        encoding="utf-8",
    )
    percorso_python = os.pathsep.join(filter(None, [str(avvio), os.environ.get("PYTHONPATH")]))
    esito = copia.esegui_main("mini_cat.csv", "y", "1", {
        "HOME": str(vuota), "USERPROFILE": str(vuota), "APPDATA": str(vuota),
        "NLTK_DATA": str(nltk_data), "PYTHONPATH": percorso_python,
    })
    assert esito.returncode == 0, _info(esito)
    assert esito.stdout.count("Error applying replace_synonyms") == 2, _info(esito)
    # NLTK 3.10 scrive «Resource 'wordnet' not found.»; le versioni precedenti
    # colorano il nome con codici ANSI, che si tolgono prima del confronto.
    testo = re.sub(r"\x1b\[[0-9;]*m", "", esito.stdout + esito.stderr)
    assert re.search(r"Resource '?wordnet'? not found", testo), _info(esito)
    df = copia.verifica_i1_i4("mini_cat.csv", ["color", "job", "y"], 60, attributi_numerici=set())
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
    df = copia.verifica_i1_i4("mini_y12.csv", ["age", "color", "y"], 60, attributi_numerici={"age"})
    gruppi = df[df["symptom_name"].isin([
        "Unprivileged Positive Probability", "Privileged Positive Probability"
    ])]
    assert len(gruppi) > 0
    assert gruppi["pre_symptom_value"].between(1, 2).all()
    copia.verifica_i5()
