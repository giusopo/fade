from analysis.symptom import Symptom, symptom_registry


@symptom_registry.register
class ImbalanceRatio(Symptom):
    """
    Ratio of the minimum to the maximum category count.
    Range: [0, 1], where 1 is perfectly balanced.
    """

    name = 'Imbalance Ratio'
    order = 40

    def compute(self, context):
        counts = context.feature.value_counts().values
        if len(counts) == 0:
            return 0.0
        return counts.min() / counts.max()
