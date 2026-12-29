"""Common interface of the mutation operators and their registry.

Each operator is a class in ``mutation/operators/``.
"""
import math
import numbers
from abc import abstractmethod

import numpy as np

from randomness import random_seed
from registry import Component, Registry
from utils.analysis_helpers import NUMERIC, get_column_type


class MutationOperator(Component):
    """
    A mutation that simulates the evolution of one feature of a dataset.

    Attributes (besides those of Component):
        title (str): Name shown on the console; by default it derives from ``name``.
        column_types (tuple): Column types it applies to (NUMERIC, CATEGORICAL).
        default_params (dict): Configurable parameters with their default value.
        params (dict): Parameters in use: the defaults, updated with the values
            given to the constructor.
    """

    title = ''
    column_types = ()
    default_params = {}

    def __init__(self, **params):
        """
        Args:
            **params: Values that replace those of ``default_params``.

        Raises:
            ValueError: If a parameter is unknown or its value is not valid.
        """
        unknown = sorted(set(params) - set(self.default_params))
        if unknown:
            raise ValueError(f"Unknown parameters for {self.name}: {', '.join(unknown)}. "
                             f"Available: {', '.join(self.default_params)}.")
        self.params = {**self.default_params, **params}
        self._validate_params()

    def supports(self, series):
        """Whether the operator applies to the type of this column."""
        return get_column_type(series) in self.column_types

    def apply(self, df, column, rng=None):
        """
        Mutate a column.

        Args:
            df (pd.DataFrame): The dataset, which is not modified.
            column (str): The column to mutate.
            rng (np.random.Generator | None): Source of all the randomness of the
                mutation. The pipeline always supplies it; without it, a new one
                is derived from ``numpy.random``.

        Returns:
            pd.DataFrame: A copy of the dataset with the mutated column.

        Raises:
            ValueError: If the column does not exist or cannot be mutated.
        """
        if column not in df.columns:
            raise ValueError(f"The feature {column} does not exist in the DataFrame.")
        self._check_column(df[column])
        modified_df = df.copy()
        self._rng = np.random.default_rng(random_seed()) if rng is None else rng
        modified_rows = self._mutate(modified_df, column)
        self._show_comparison(df, modified_df, modified_rows, column)
        return modified_df

    @abstractmethod
    def _mutate(self, df, column):
        """Mutate the column of ``df`` in place and return the indices of the selected rows."""

    def _check_column(self, series):
        """Raise ValueError if a column of a supported type still cannot be mutated."""

    def _select_rows(self, df, percentage, rng=None):
        """Indices of a random sample of the rows, without repetitions.

        The sample comes from the generator received by ``apply``, unless the
        operator passes another one.
        """
        num_rows = int(len(df) * (percentage / 100.0))
        rng = self._rng if rng is None else rng
        return rng.choice(df.index.to_numpy(), num_rows, replace=False)

    def _validate_params(self):
        """Raise ValueError if a parameter is not valid. Operators with parameters override it."""

    def _check_percentage(self, param):
        self._check_number(param, minimum=0, maximum=100)

    def _check_number(self, param, minimum=-math.inf, maximum=math.inf, integer=False):
        """Raise ValueError unless the parameter is a number in [minimum, maximum]."""
        value = self.params[param]
        expected_type = numbers.Integral if integer else numbers.Real
        if (not isinstance(value, expected_type) or isinstance(value, bool)
                or not minimum <= value <= maximum):
            kind = 'an integer' if integer else 'a number'
            raise ValueError(f"{self.name}: {param} must be {kind} between {minimum} and {maximum}, "
                             f"not {value!r}.")

    def _show_comparison(self, original_df, modified_df, modified_rows, column):
        """Print the original and the modified value of the selected rows."""
        title = self.title or self.name.replace('_', ' ').title()
        print(f"\n{'='*60}")
        print(f"COMPARISON: {title} on feature '{column}'")
        print(f"{'='*60}")
        print(f"Modified {len(modified_rows)} rows out of {len(original_df)} total rows")
        print(f"{'='*60}")

        print("\nPRE- AND POST-CHANGE COMPARISON:")
        print("-" * 60)
        for idx in sorted(modified_rows):
            print(f"Row {idx:4d}: {original_df.loc[idx, column]} → {modified_df.loc[idx, column]}")

        print(f"\n{'='*60}\n")


class NumericOperator(MutationOperator):
    """An operator that does arithmetic on numeric columns."""

    column_types = (NUMERIC,)

    def _check_column(self, series):
        # Boolean columns count as numeric, but arithmetic does not apply to them
        if not np.issubdtype(series.dtype, np.number):
            raise ValueError(f"The feature {series.name} is not a numerical type.")


operator_registry = Registry('mutation operator', MutationOperator, 'mutation.operators')
