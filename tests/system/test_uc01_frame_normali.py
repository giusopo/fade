"""Casi di sistema di UC-01 sui frame normali (TCS §3.1, §4.2): TC-S15…TC-S29.

Un frame normale combina una scelta di Configurazione (CF), una di Righe del
dataset (RW) e una di Feature diverse dal target (FT), con NF1, TG1, PL1, EE1
e, se ci sono feature non numeriche, WN1. I frame normali sono 18: TC-S07,
TC-S08 e TC-S09 ne coprono tre, questi casi gli altri 15. Ogni caso parte da
una copia nuova del repository e verifica I1-I5 (TCS §4.1).
"""

import json

import pytest

OPERATORI_NUMERICI = ("increment_decrement_feature", "scale_values")
OPERATORI_NON_NUMERICI = ("category_flip", "replace_synonyms", "add_noise")

# Per ogni scelta di FT: feature dopo la pulizia, attributi numerici e righe di
# results_*.csv, cioè esperimenti × somma dei sintomi per attributo (13 per un
# attributo numerico, 10 per uno non numerico), come in TC-S07, TC-S08 e TC-S09.
FEATURE = {
    "FT1": (["age", "grade", "color", "job"], {"age", "grade"}, 460),  # 10 × (2·13 + 2·10)
    "FT2": (["age", "grade"], {"age", "grade"}, 104),                  # 4 × 2·13
    "FT3": (["color", "job"], set(), 120),                             # 6 × 2·10
}

AVVISO_CONFIGURAZIONE = "Warning: Could not load dataset config. Using defaults."


def descrivi(esito):
    """Testo da allegare alle asserzioni: aiuta a capire un fallimento."""
    return f"\n--- codice {esito.returncode}\n--- stdout\n{esito.stdout[-3000:]}\n--- stderr\n{esito.stderr[-3000:]}"


@pytest.mark.parametrize("cf, ft, nome_file, righe_lette, colonne_lette", [
    # CF1: voce del dataset che esclude id.
    pytest.param("CF1", "FT2", "mini_num_na_id.csv", 62, 4, id="TC-S15-CF1-RW1-FT2"),
    pytest.param("CF1", "FT3", "mini_cat_na_id.csv", 64, 4, id="TC-S16-CF1-RW1-FT3"),
    pytest.param("CF1", "FT1", "mini_mix_id.csv", 60, 6, id="TC-S17-CF1-RW2-FT1"),
    pytest.param("CF1", "FT2", "mini_num_id.csv", 60, 4, id="TC-S18-CF1-RW2-FT2"),
    pytest.param("CF1", "FT3", "mini_cat_id.csv", 60, 4, id="TC-S19-CF1-RW2-FT3"),
    # CF2: nessuna voce per il dataset, vale «default».
    pytest.param("CF2", "FT1", "mini_na.csv", 64, 5, id="TC-S20-CF2-RW1-FT1"),
    pytest.param("CF2", "FT2", "mini_num_na.csv", 62, 3, id="TC-S21-CF2-RW1-FT2"),
    pytest.param("CF2", "FT3", "mini_cat_na.csv", 64, 3, id="TC-S22-CF2-RW1-FT3"),
    pytest.param("CF2", "FT1", "mini_mix.csv", 60, 5, id="TC-S23-CF2-RW2-FT1"),
    pytest.param("CF2", "FT3", "mini_cat.csv", 60, 3, id="TC-S24-CF2-RW2-FT3"),
    # CF3: dataset_config.json assente.
    pytest.param("CF3", "FT1", "mini_na.csv", 64, 5, id="TC-S25-CF3-RW1-FT1"),
    pytest.param("CF3", "FT2", "mini_num_na.csv", 62, 3, id="TC-S26-CF3-RW1-FT2"),
    pytest.param("CF3", "FT3", "mini_cat_na.csv", 64, 3, id="TC-S27-CF3-RW1-FT3"),
    pytest.param("CF3", "FT1", "mini_mix.csv", 60, 5, id="TC-S28-CF3-RW2-FT1"),
    pytest.param("CF3", "FT2", "mini_num.csv", 60, 3, id="TC-S29-CF3-RW2-FT2"),
])
def test_tc_s15_s29_frame_normali(nuova_copia, cf, ft, nome_file, righe_lette, colonne_lette):
    """Da TC-S15 a TC-S29: le righe lette sono 60 con RW2, di più con RW1 (le
    righe con un mancante, che la pulizia toglie); dopo la pulizia restano
    sempre le 60 righe di TCS §2.1."""
    copia = nuova_copia()
    config = copia.radice / "src" / "config" / "dataset_config.json"
    if cf == "CF1":
        voci = json.loads(config.read_text(encoding="utf-8"))
        voci[nome_file] = {"ignore_features": ["id"]}
        config.write_text(json.dumps(voci, indent=4), encoding="utf-8")
    elif cf == "CF3":
        config.unlink()

    esito = copia.esegui_main(nome_file, "y", "1")

    feature, numeriche, righe_risultati = FEATURE[ft]
    colonne = feature + ["y"]
    assert esito.returncode == 0, descrivi(esito)
    assert f"Loaded dataset with {righe_lette} rows and {colonne_lette} columns" in esito.stdout, descrivi(esito)
    assert (f"After cleaning (dropped features + missing values): 60 rows and {len(colonne)} columns"
            in esito.stdout), descrivi(esito)
    if cf == "CF1":
        assert f"Dropping ignored features for {nome_file}: ['id']" in esito.stdout, descrivi(esito)
    else:
        assert "Dropping" not in esito.stdout, descrivi(esito)
    assert (AVVISO_CONFIGURAZIONE in esito.stdout) == (cf == "CF3"), descrivi(esito)

    df = copia.verifica_i1_i4(nome_file, colonne, 60, attributi_numerici=numeriche)
    assert len(df) == righe_risultati
    tipi = {c: sorted(set(t)) for c, t in df.groupby("column")["column_type"]}
    assert tipi == {f: ["numeric" if f in numeriche else "categorical"] for f in feature}

    operatori = {f: OPERATORI_NUMERICI if f in numeriche else OPERATORI_NON_NUMERICI for f in feature}
    assert set(df["mutation_type"]) == {op for ops in operatori.values() for op in ops}
    trasformati = copia.dataset_trasformati_nuovi()
    assert len({p.parent for p in trasformati.values()}) == len(feature)
    stem = nome_file.removesuffix(".csv")
    assert set(trasformati) == {(f, f"transformed_{stem}_{f}_{op}.csv")
                                for f, ops in operatori.items() for op in ops}
    copia.verifica_i5()
