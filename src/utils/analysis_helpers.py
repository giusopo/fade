import pandas as pd


def get_applicable_operators(column, df):
    """Determine applicable mutation operators based on column data type."""
    if pd.api.types.is_numeric_dtype(df[column]):
        return ['increment_decrement_feature', 'scale_values']
    else:
        return ['category_flip', 'replace_synonyms', 'add_noise']
