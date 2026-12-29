import string
import numpy as np

from mutation.mutation_operator import MutationOperator, operator_registry
from utils.analysis_helpers import CATEGORICAL


@operator_registry.register
class AddNoise(MutationOperator):
    """
    Noise Injection (Textual)
    Simulates typographical errors by injecting character-level noise (swaps,
    insertions, deletions, substitutions) into textual features.

    For categorical features it creates a single mutation per category and
    applies it to all the selected rows, to keep the category structure.

    Parameters:
    - percentage: The percentage of rows to modify.
    - max_categories: The largest number of distinct values of a categorical
      feature; with more values the feature is free text and each row gets its
      own noise.
    - max_operations: The largest number of noise operations on a text.
    """

    name = 'add_noise'
    column_types = (CATEGORICAL,)
    default_params = {'percentage': 10, 'max_categories': 45, 'max_operations': 3}
    order = 50

    def _validate_params(self):
        self._check_percentage('percentage')
        self._check_number('max_categories', minimum=0, integer=True)
        self._check_number('max_operations', minimum=1, integer=True)

    def _mutate(self, df, column):
        unique_values = df[column].unique()
        rows_to_modify = self._select_rows(df, self.params['percentage'], self._rng)

        if len(unique_values) <= self.params['max_categories']:
            # Categorical feature: the same noise for all the rows of a category
            mutations = {value: self._introduce_noise(value, self._rng) for value in unique_values
                         if isinstance(value, str)}
            for idx in rows_to_modify:
                value = df.at[idx, column]
                if value in mutations:
                    df.at[idx, column] = mutations[value]
        else:
            # Free text: a different noise for each row
            for idx in rows_to_modify:
                if isinstance(df.at[idx, column], str):
                    df.at[idx, column] = self._introduce_noise(df.at[idx, column], self._rng)

        return rows_to_modify

    def _introduce_noise(self, text, rng=None):
        """Apply from 1 to ``max_operations`` random character operations to the text."""
        if len(text) < 2:
            return text

        text_list = list(text)
        noise_operations = ['swap', 'insert', 'delete', 'substitute']
        rng = rng or getattr(self, '_rng', None) or np.random.default_rng()
        num_operations = int(rng.integers(1, min(self.params['max_operations'], len(text_list)) + 1))

        for _ in range(num_operations):
            operation = rng.choice(noise_operations)

            if operation == 'swap' and len(text_list) > 1:
                # Swap two adjacent characters
                idx = int(rng.integers(0, len(text_list) - 1))
                text_list[idx], text_list[idx + 1] = text_list[idx + 1], text_list[idx]

            elif operation == 'insert':
                # Insert a random character
                idx = int(rng.integers(0, len(text_list) + 1))
                char = rng.choice(list(string.ascii_lowercase + ' '))
                text_list.insert(idx, char)

            elif operation == 'delete' and len(text_list) > 1:
                # Delete a random character
                idx = int(rng.integers(0, len(text_list)))
                text_list.pop(idx)

            elif operation == 'substitute':
                # Substitute a character with a random one
                idx = int(rng.integers(0, len(text_list)))
                char = rng.choice(list(string.ascii_lowercase + ' '))
                text_list[idx] = char

        return ''.join(text_list)
