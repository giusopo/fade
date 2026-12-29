import numpy as np

from mutation.mutation_operator import MutationOperator, operator_registry
from utils.analysis_helpers import CATEGORICAL


@operator_registry.register
class CategoryFlip(MutationOperator):
    """
    Category Flip (Categorical/Textual)
    Simulates data entry or labeling errors by randomly reassigning some
    instances of each category to another existing category.

    Parameters:
    - percentage: The percentage of instances of each category to reassign (at
      least one instance per category).
    """

    name = 'category_flip'
    column_types = (CATEGORICAL,)
    default_params = {'percentage': 15}
    order = 30

    def _validate_params(self):
        self._check_percentage('percentage')

    def _check_column(self, series):
        if len(series.unique()) < 2:
            raise ValueError(f"Feature {series.name} must have at least 2 categories for flipping.")

    def _mutate(self, df, column):
        unique_categories = df[column].unique()
        modified_rows = []
        for category in unique_categories:
            # Computed on the column as modified so far: a row that has already
            # been flipped can be flipped again
            category_indices = df[df[column] == category].index.tolist()
            if len(category_indices) == 0:
                continue

            # Randomly select the instances to flip
            num_to_flip = max(1, int(len(category_indices) * (self.params['percentage'] / 100.0)))
            indices_to_flip = self._rng.choice(
                np.asarray(category_indices), min(num_to_flip, len(category_indices)), replace=False).tolist()
            modified_rows.extend(indices_to_flip)

            # Move them to random other categories
            other_categories = [cat for cat in unique_categories if cat != category]
            for idx in indices_to_flip:
                df.loc[idx, column] = self._rng.choice(other_categories)

        return modified_rows
