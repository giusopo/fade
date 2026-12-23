import pandas as pd

NUMERIC = 'numeric'
CATEGORICAL = 'categorical'


def get_column_type(series):
    """Type of a column, as it appears in the results: numeric or categorical (any other type)."""
    return NUMERIC if pd.api.types.is_numeric_dtype(series) else CATEGORICAL


def get_applicable_operators(column, df):
    """Determine applicable mutation operators based on column data type."""
    if pd.api.types.is_numeric_dtype(df[column]):
        return ['increment_decrement_feature', 'scale_values']
    else:
        return ['category_flip', 'replace_synonyms', 'add_noise']
