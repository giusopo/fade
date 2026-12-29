import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from analysis.symptom import Symptom, symptom_registry

# A numeric target with more distinct values than this is a regression target
MAX_CLASSES = 20


@symptom_registry.register
class MutualInformation(Symptom):
    """
    Mutual information between the feature and the target, 0 if the estimate
    fails. For numeric features scikit-learn adds random noise, drawn from
    numpy's global generator.
    """

    name = 'Mutual Information'
    order = 70

    def compute(self, context):
        x = context.feature.values.reshape(-1, 1)
        y = context.target.values

        try:
            if pd.api.types.is_numeric_dtype(context.target) and context.target.nunique() > MAX_CLASSES:
                estimate = mutual_info_regression(
                    x, y, discrete_features=not context.is_numeric,
                    random_state=_random_state(context))
            elif context.is_numeric:
                estimate = mutual_info_classif(x, y, random_state=_random_state(context))
            else:
                # scikit-learn needs numbers: encode the categories
                codes = context.feature.astype('category').cat.codes.values.reshape(-1, 1)
                estimate = mutual_info_classif(codes, y, discrete_features=True,
                                               random_state=_random_state(context))
            return estimate[0]
        except Exception:
            return 0.0


def _random_state(context):
    """scikit-learn versions in the project accept an integer random_state."""
    return int(context.rng.integers(0, 2**32 - 1)) if context.rng is not None else None
