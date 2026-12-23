from scipy.stats import kurtosis

from analysis.symptom import NumericSymptom, symptom_registry


@symptom_registry.register
class Kurtosis(NumericSymptom):
    """Pearson's kurtosis with bias correction (3 for a normal distribution)."""

    name = 'Kurtosis'
    order = 50

    def compute(self, context):
        return kurtosis(context.feature, fisher=False, bias=False)
