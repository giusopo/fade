import numpy as np

from mutation.mutation_operator import NumericOperator, operator_registry


@operator_registry.register
class IncrementDecrementFeature(NumericOperator):
    """
    Value Increment/Decrement (Numeric)
    Simulates small measurement errors or natural fluctuations in the data by
    randomly increasing or decreasing numeric feature values.

    Parameters:
    - percentage: The percentage of rows to modify.
    - range_percentage: The largest variation, up or down, as a percentage of
      the feature's range.
    """

    name = 'increment_decrement_feature'
    title = 'Increment/Decrement Feature'
    default_params = {'percentage': 20, 'range_percentage': 5}
    order = 10

    def _validate_params(self):
        self._check_percentage('percentage')
        self._check_percentage('range_percentage')

    def _mutate(self, df, column):
        feature_range = df[column].max() - df[column].min()
        max_variation = (self.params['range_percentage'] / 100.0) * feature_range

        rows_to_modify = self._select_rows(df, self.params['percentage'], self._rng)

        # Work on floats, then go back to the original dtype
        original_dtype = df[column].dtype
        df[column] = df[column].astype(float)
        for idx in rows_to_modify:
            df.loc[idx, column] += self._rng.uniform(-max_variation, max_variation)
        df[column] = df[column].astype(original_dtype)

        return rows_to_modify
