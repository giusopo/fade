from scipy.stats import skew

from analysis.symptom import NumericSymptom, symptom_registry


@symptom_registry.register
class Skewness(NumericSymptom):
    """Skewness with bias correction (0 for a symmetric distribution)."""

    name = 'Skewness'
    order = 60

    def compute(self, context):
        return skew(context.feature, bias=False)
