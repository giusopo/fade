import pandas as pd

NUMERIC = 'numeric'
CATEGORICAL = 'categorical'


def get_column_type(series):
    """Type of a column, as it appears in the results: numeric or categorical (any other type)."""
    return NUMERIC if pd.api.types.is_numeric_dtype(series) else CATEGORICAL
