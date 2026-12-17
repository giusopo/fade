"""Casi di unità di S4 get_applicable_operators (src/utils/analysis_helpers.py): UT-16.

Classi di riferimento (documento interno §3.2, RE §6.3): CE01 colonna numerica
non intera, CE02 colonna non numerica, CE03 colonna categoriale codificata con
interi.
"""

import pandas as pd
import pytest

OPERATORI_NUMERICI = ["increment_decrement_feature", "scale_values"]
OPERATORI_NON_NUMERICI = ["category_flip", "replace_synonyms", "add_noise"]


@pytest.fixture
def get_applicable_operators(importa):
    return importa("utils.analysis_helpers").get_applicable_operators


@pytest.fixture
def df_tre_colonne():
    return pd.DataFrame({
        "reale": [1.5, 2.5, 3.5, 4.5],
        "testo": ["red", "green", "blue", "red"],
        # Categoria codificata con interi (es. 0 = single, 1 = married, 2 = divorced).
        "categoria_intera": [0, 1, 2, 1],
    })


@pytest.mark.blackbox
@pytest.mark.parametrize("colonna, attesi", [
    pytest.param("reale", OPERATORI_NUMERICI, id="CE01-numerica-non-intera"),
    pytest.param("testo", OPERATORI_NON_NUMERICI, id="CE02-non-numerica"),
    pytest.param("categoria_intera", OPERATORI_NUMERICI, id="CE03-categoriale-intera"),
])
def test_ut16_get_applicable_operators(get_applicable_operators, df_tre_colonne, colonna, attesi):
    """UT-16: gli operatori dipendono solo dal tipo della colonna (RE §6.3)."""
    assert get_applicable_operators(colonna, df_tre_colonne) == attesi
