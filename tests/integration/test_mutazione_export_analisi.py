"""IT-02 e IT-03: mutazione/sintomi verso export e export verso S9."""

import random

import numpy as np
import pandas as pd


def _esporta_flusso(importa, copia_isolata, nome_dataset, seme=67):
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
                entries.append({
                    "mutation_source_feature": feature, "dataset": nome_dataset,
                    "mutation_source_feature_type": tipo, "mutation_type": nome_op,
                    "sensitive_attr_analyzed": sensibile,
                    **{f"pre_{k}": v for k, v in baseline[sensibile].items()},
                    **{f"post_{k}": v for k, v in post.items()},
                })
    path = export(entries, nome_dataset)
    return Path(path), numero_esperimenti


from pathlib import Path


def test_it02_s3_verso_s7_mini_num(importa, copia_isolata):
    results, esperimenti = _esporta_flusso(importa, copia_isolata, "mini_num.csv")
    df = pd.read_csv(results)
    assert esperimenti == 4
    assert len(df) == 104
    assert list(df.columns) == ["column", "dataset", "column_type", "mutation_type", "is_sensitive",
        "sensitive_attr_analyzed", "symptom_name", "pre_symptom_value", "post_symptom_value",
        "symptom_difference", "symptom_abs_difference", "symptom_percent_change"]
    assert (df.groupby(["column", "mutation_type", "sensitive_attr_analyzed"]).size() == 13).all()


def test_it03_s7_verso_s9_mini_cat(importa, copia_isolata, monkeypatch):
    from types import SimpleNamespace
    import shutil
    mutazione = importa("mutation.mutation_operator")
    monkeypatch.setattr(mutazione, "wordnet", SimpleNamespace(synsets=lambda parola: []))
    # La fixture comune copia i risultati legacy del repository; IT-03 deve
    # analizzare soltanto il file appena prodotto da questo caso.
    risultati_dir = copia_isolata / "results"
    shutil.rmtree(risultati_dir)
    risultati_dir.mkdir()
    results, esperimenti = _esporta_flusso(importa, copia_isolata, "mini_cat.csv")
    assert esperimenti == 6
    modulo = importa("statistical_analysis.run_analysis_rq1")
    monkeypatch.setattr(modulo, "RESULTS_DIR", results.parent)
    modulo.main()
    analisi = pd.read_csv(results.parent / "fade_analysis.csv")
    sensibilita = pd.read_csv(results.parent / "symptom_sensitivity_results.csv")
    assert len(analisi) == 6
    assert len(sensibilita) == 10
