from analysis.symptom import GroupSymptom, symptom_registry


@symptom_registry.register
class UnprivilegedGroupUnbalance(GroupSymptom):
    """Ratio of the unprivileged group's positive outcome rate to the overall one, 0 if the latter is 0."""

    name = 'Unprivileged Group Unbalance'
    order = 120

    def compute(self, context):
        if context.global_rate > 0:
            return context.group_rates.unprivileged / context.global_rate
        return 0.0
