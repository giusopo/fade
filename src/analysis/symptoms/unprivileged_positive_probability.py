from analysis.symptom import GroupSymptom, symptom_registry


@symptom_registry.register
class UnprivilegedPositiveProbability(GroupSymptom):
    """Positive outcome rate of the unprivileged group."""

    name = 'Unprivileged Positive Probability'
    order = 100

    def compute(self, context):
        return context.group_rates.unprivileged
