from scipy.stats import kendalltau

from analysis.symptom import NumericSymptom, symptom_registry


@symptom_registry.register
class KendallTau(NumericSymptom):
    """Kendall rank correlation between the feature and the target, None if it cannot be computed."""

    name = 'Kendall Tau'
    order = 80

    def compute(self, context):
        try:
            return kendalltau(context.feature, context.target).correlation
        except Exception:
            return None
