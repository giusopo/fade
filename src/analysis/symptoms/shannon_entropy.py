import numpy as np

from analysis.symptom import Symptom, symptom_registry


@symptom_registry.register
class ShannonEntropy(Symptom):
    """Shannon entropy (natural logarithm) of the category frequencies."""

    name = 'Shannon Entropy'
    order = 20

    def compute(self, context):
        frequencies = context.feature.value_counts(normalize=True)
        if len(frequencies) <= 1:
            return 0.0
        return -np.sum(frequencies * np.log(frequencies + 1e-12))
