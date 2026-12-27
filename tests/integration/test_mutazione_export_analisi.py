"""IT-02 e IT-03: mutazione/sintomi verso export e export verso S9."""

import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def _esporta_flusso(importa, copia_isolata, nome_dataset, cartella, seme=67):
    """Costruisce i result_entry come main.py, li esporta e sposta il file in cartella.

    L'export scrive nella results/ della copia condivisa dalla sessione, che
    contiene anche i risultati della baseline: il file prodotto si sposta in una
    cartella propria del caso, senza toccare il resto della copia.
    Restituisce il percorso del file e il numero di esperimenti, cioè di coppie
    (feature mutata, operatore).
    """
    load = importa("data.loader").load_dataset
    preproc = importa("data.preprocessor").DataPreprocessor()
    ops = importa("utils.analysis_helpers").get_applicable_operators
    Calculator = importa("analysis.symptom_calculator").SymptomCalculator
    MutationOperator = importa("mutation.mutation_operator").MutationOperator
    export = importa("utils.result_handlers").export_streamlined_results
    df, _ = preproc.clean_data_only(load(str(copia_isolata / "data" / nome_dataset)), nome_dataset)
    target = "y"
    features = [c for c in df.columns if c != target]
    random.seed(seme); np.random.seed(seme)
    base_calc = Calculator(df, target, 1)
    baseline = {f: base_calc.calculate_symptoms_for_feature(f) for f in features}
    mutatore = MutationOperator(df)
    entries = []
    numero_esperimenti = 0
    for feature in features:
        tipo = "numeric" if pd.api.types.is_numeric_dtype(df[feature]) else "categorical"
        for nome_op in ops(feature, df):
            numero_esperimenti += 1
            mutato = getattr(mutatore, nome_op)(feature)
            calc = Calculator(mutato, target, 1)
            for sensibile in features:
                post = calc.calculate_symptoms_for_feature(sensibile)
                # Stesse chiavi del result_entry di main.py (L151-L160).
                entries.append({
                    "mutation_source_feature": feature, "dataset": nome_dataset,
                    "mutation_source_feature_type": tipo, "mutation_type": nome_op,
                    "sensitive_attr_analyzed": sensibile,
                    "sensitive_attr_type": ("numeric" if pd.api.types.is_numeric_dtype(df[sensibile])
                                            else "categorical"),
                    **{f"pre_{k}": v for k, v in baseline[sensibile].items()},
                    **{f"post_{k}": v for k, v in post.items()},
                })
    prodotto = Path(export(entries, nome_dataset))
    return Path(shutil.move(prodotto, Path(cartella) / prodotto.name)), numero_esperimenti


def test_it02_s3_verso_s7_mini_num(importa, copia_isolata, tmp_path):
    """IT-02: results_*.csv di 104 righe (4 esperimenti × 2 attributi × 13
    sintomi), 13 righe per ogni terna (feature mutata, operatore, attributo)."""
    results, esperimenti = _esporta_flusso(importa, copia_isolata, "mini_num.csv", tmp_path)
    df = pd.read_csv(results)
    assert esperimenti == 4
    assert len(df) == 104
    assert list(df.columns) == ["column", "dataset", "column_type", "mutation_type", "is_sensitive",
        "sensitive_attr_analyzed", "symptom_name", "pre_symptom_value", "post_symptom_value",
        "symptom_difference", "symptom_abs_difference", "symptom_percent_change"]
    assert (df.groupby(["column", "mutation_type", "sensitive_attr_analyzed"]).size() == 13).all()


def test_it03_s7_verso_s9_mini_cat(importa, copia_isolata, monkeypatch, tmp_path):
    """IT-03: fade_analysis.csv di 6 righe, una per esperimento;
    symptom_sensitivity_results.csv di 10 righe, una per sintomo calcolabile
    su attributi non numerici."""
    # replace_synonyms usa il corpus WordNet della cache di NLTK, come in
    # main.py (TP §4: il corpus si scarica prima dei test).
    # RESULTS_DIR punta alla cartella del caso, che contiene solo il file appena
    # prodotto: nella results/ della copia ci sono anche i risultati della baseline.
    results, esperimenti = _esporta_flusso(importa, copia_isolata, "mini_cat.csv", tmp_path)
    assert esperimenti == 6
    modulo = importa("statistical_analysis.run_analysis_rq1")
    monkeypatch.setattr(modulo, "RESULTS_DIR", results.parent)
    modulo.main()
    analisi = pd.read_csv(results.parent / "fade_analysis.csv")
    sensibilita = pd.read_csv(results.parent / "symptom_sensitivity_results.csv")
    assert len(analisi) == 6
    esperimenti_attesi = {(f, op) for f in ("color", "job")
                          for op in ("category_flip", "replace_synonyms", "add_noise")}
    assert set(zip(analisi["Feature"], analisi["Mutation"])) == esperimenti_attesi
    assert len(sensibilita) == 10
    # I 13 sintomi tranne Kurtosis, Skewness e Kendall Tau, None sugli attributi non numerici.
    assert set(sensibilita["Symptom"]) == {
        "Gini Index", "Shannon Entropy", "Simpson Diversity", "Imbalance Ratio",
        "Unprivileged Positive Probability", "Privileged Positive Probability",
        "Data Statistical Parity", "Unprivileged Group Unbalance",
        "Privileged Group Unbalance", "Mutual Information",
    }
