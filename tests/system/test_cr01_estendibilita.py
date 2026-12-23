"""Caso di sistema di CR-01: TC-S30, estensione di FADE con soli file nuovi."""

import pandas as pd

OPERATORE = '''
from mutation.mutation_operator import MutationOperator, operator_registry


@operator_registry.register
class ShiftValues(MutationOperator):
    name = 'shift_values'
    column_types = ('numeric',)
    default_params = {'amount': 1000}

    def _mutate(self, df, column):
        df[column] += self.params['amount']
        return df.index
'''

SINTOMO = '''
from analysis.symptom import NumericSymptom, symptom_registry


@symptom_registry.register
class Maximum(NumericSymptom):
    name = 'Maximum'

    def compute(self, context):
        return context.feature.max()
'''


def _info(esito):
    return f"\ncode={esito.returncode}\nstdout:\n{esito.stdout[-2500:]}\nstderr:\n{esito.stderr[-2500:]}"


def test_tc_s30_nuovo_operatore_e_nuovo_sintomo(nuova_copia):
    """TC-S30: come TC-S08 (mini_num.csv), con un operatore e un sintomo
    aggiunti alla copia come file nuovi. Compaiono nei risultati, dopo quelli
    esistenti, e nell'analisi statistica, senza modificare nessun file."""
    copia = nuova_copia(con_results=False)
    for percorso, codice in (("mutation/operators/shift_values.py", OPERATORE),
                             ("analysis/symptoms/maximum.py", SINTOMO)):
        nuovo = copia.radice / "src" / percorso
        assert not nuovo.exists()
        nuovo.write_text(codice, encoding="utf-8")

    esito = copia.esegui_main("mini_num.csv", "y", "1")

    assert esito.returncode == 0, _info(esito)
    df = copia.verifica_i1_i4("mini_num.csv", ["age", "grade", "y"], 60, attributi_numerici={"age", "grade"})
    # 2 feature × 3 operatori = 6 esperimenti × 2 attributi × 14 sintomi.
    assert len(df) == 168
    assert list(df["mutation_type"].unique()) == ["increment_decrement_feature", "scale_values", "shift_values"]
    assert df["symptom_name"].nunique() == 14
    assert df["symptom_name"].iloc[13] == "Maximum"
    nuove = df[(df["mutation_type"] == "shift_values") & (df["symptom_name"] == "Maximum")
               & (df["column"] == df["sensitive_attr_analyzed"])]
    assert (nuove["symptom_difference"] == 1000).all() and len(nuove) == 2

    analisi = copia.esegui_analisi()

    assert analisi.returncode == 0, _info(analisi)
    assert "shift_values" in set(pd.read_csv(copia.results / "fade_analysis.csv")["Mutation"])
    assert "Maximum" in set(pd.read_csv(copia.results / "symptom_sensitivity_results.csv")["Symptom"])
