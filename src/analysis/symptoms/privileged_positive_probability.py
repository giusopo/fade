from analysis.symptom import GroupSymptom, symptom_registry


@symptom_registry.register
class PrivilegedPositiveProbability(GroupSymptom):
    """Positive outcome rate of the privileged group."""

    name = 'Privileged Positive Probability'
    order = 110

    def compute(self, context):
        return context.group_rates.privileged
