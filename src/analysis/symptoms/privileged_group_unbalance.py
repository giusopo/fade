from analysis.symptom import GroupSymptom, symptom_registry


@symptom_registry.register
class PrivilegedGroupUnbalance(GroupSymptom):
    """Ratio of the privileged group's positive outcome rate to the overall one, 0 if the latter is 0."""

    name = 'Privileged Group Unbalance'
    order = 130

    def compute(self, context):
        if context.global_rate > 0:
            return context.group_rates.privileged / context.global_rate
        return 0.0
