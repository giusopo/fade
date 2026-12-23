from analysis.symptom import GroupSymptom, symptom_registry


@symptom_registry.register
class DataStatisticalParity(GroupSymptom):
    """Absolute difference between the positive outcome rates of the two groups."""

    name = 'Data Statistical Parity'
    order = 90

    def compute(self, context):
        return abs(context.group_rates.unprivileged - context.group_rates.privileged)
