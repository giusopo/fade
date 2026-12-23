"""Caso UT-16: tipo di colonna (S4, src/utils/analysis_helpers.py) e operatori applicabili.

Classi di riferimento (RE §6.3): CE01 colonna numerica
non intera, CE02 colonna non numerica, CE03 colonna categoriale codificata con
interi. Da CR-01 gli operatori applicabili si ottengono dal registry.
"""

import pandas as pd
import pytest

OPERATORI_NUMERICI = ["increment_decrement_feature", "scale_values"]
OPERATORI_NON_NUMERICI = ["category_flip", "replace_synonyms", "add_noise"]


@pytest.fixture
def df_tre_colonne():
    return pd.DataFrame({
        "reale": [1.5, 2.5, 3.5, 4.5],
        "testo": ["red", "green", "blue", "red"],
        # Categoria codificata con interi (es. 0 = single, 1 = married, 2 = divorced).
        "categoria_intera": [0, 1, 2, 1],
    })


@pytest.mark.blackbox
@pytest.mark.parametrize("colonna, tipo, operatori", [
    pytest.param("reale", "numeric", OPERATORI_NUMERICI, id="CE01-numerica-non-intera"),
    pytest.param("testo", "categorical", OPERATORI_NON_NUMERICI, id="CE02-non-numerica"),
    pytest.param("categoria_intera", "numeric", OPERATORI_NUMERICI, id="CE03-categoriale-intera"),
])
def test_ut16_tipo_di_colonna_e_operatori_applicabili(importa, df_tre_colonne, colonna, tipo, operatori):
    """UT-16: gli operatori applicabili, e il loro ordine, dipendono solo dal
    tipo della colonna (RE §6.3)."""
    serie = df_tre_colonne[colonna]
    registry = importa("mutation.mutation_operator").operator_registry

    assert importa("utils.analysis_helpers").get_column_type(serie) == tipo
    assert [op.name for op in registry.create() if op.supports(serie)] == operatori
