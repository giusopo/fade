import random

import pandas as pd

from mutation.mutation_operator import NumericOperator, operator_registry


@operator_registry.register
class ScaleValues(NumericOperator):
    """
    Value Scaling (Numeric)
    Simulates magnitude or unit changes by multiplying a numeric feature by a
    small random factor. Integer columns are rounded and stay integer.

    Parameters:
    - percentage: The percentage of rows to modify.
    - min_factor, max_factor: The limits of the random factor.
    """

    name = 'scale_values'
    default_params = {'percentage': 20, 'min_factor': 0.8, 'max_factor': 1.2}
    order = 20

    def _validate_params(self):
        self._check_percentage('percentage')
        self._check_number('min_factor')
        self._check_number('max_factor', minimum=self.params['min_factor'])

    def _mutate(self, df, column):
        rows_to_modify = self._select_rows(df, self.params['percentage'])

        for idx in rows_to_modify:
            scale_factor = random.uniform(self.params['min_factor'], self.params['max_factor'])
            scaled_value = df.loc[idx, column] * scale_factor
            if pd.api.types.is_integer_dtype(df[column]):
                df.loc[idx, column] = int(round(scaled_value))
            else:
                df.loc[idx, column] = scaled_value

        return rows_to_modify
