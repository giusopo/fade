import numpy as np

from analysis.symptom import Symptom, symptom_registry


@symptom_registry.register
class GiniIndex(Symptom):
    """
    Gini coefficient of inequality of the frequency distribution.
    0 = Perfectly balanced (all categories have equal frequency).
    1 = Maximum inequality (one category dominates).
    Formula: G = 2 * sum(i * x_i) / (n * sum(x_i)) - (n + 1) / n
    where x_i are the n category counts in ascending order and i starts from 1.
    """

    name = 'Gini Index'
    order = 10

    def compute(self, context):
        counts = np.sort(context.feature.value_counts().values)
        n = len(counts)
        if n == 0:
            return 0.0
        index = np.arange(1, n + 1)
        return (2 * np.sum(index * counts)) / (n * np.sum(counts)) - (n + 1) / n
