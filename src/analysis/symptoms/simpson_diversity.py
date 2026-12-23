import numpy as np

from analysis.symptom import Symptom, symptom_registry


@symptom_registry.register
class SimpsonDiversity(Symptom):
    """
    Simpson index (lambda): the probability that two randomly selected entities
    belong to the same category.
    Formula: lambda = sum(p_i^2)
    Range: [1/S, 1] where S is the number of categories.
    """

    name = 'Simpson Diversity'
    order = 30

    def compute(self, context):
        frequencies = context.feature.value_counts(normalize=True).values
        return np.sum(frequencies ** 2)
