"""Common interface of the bias symptoms and their registry.

Each symptom is a class in ``analysis/symptoms/``.
"""
from abc import abstractmethod
from functools import cached_property
from typing import NamedTuple

from registry import Component, Registry
from utils.analysis_helpers import NUMERIC, get_column_type


class GroupRates(NamedTuple):
    """Positive outcome rates of the two groups inferred for a feature."""
    unprivileged: float
    privileged: float


class SymptomContext:
    """
    The data a symptom can use: the feature under analysis and the target.

    Attributes:
        feature (pd.Series): The feature under analysis.
        target (pd.Series): The target attribute.
        positive_label (int): The label entered by the user as positive outcome.
    """

    def __init__(self, feature, target, positive_label=1, compute_group_rates=lambda: None, rng=None):
        """
        Args:
            compute_group_rates (Callable[[], GroupRates | None]): Infers the
                groups and computes their rates. It is called at most once, and
                only if a symptom needs the groups.
        """
        self.feature = feature
        self.target = target
        self.positive_label = positive_label
        self._compute_group_rates = compute_group_rates
        self.rng = rng

    @cached_property
    def is_numeric(self):
        """Whether the feature is numeric."""
        return get_column_type(self.feature) == NUMERIC

    @cached_property
    def group_rates(self):
        """GroupRates of the feature, or None if its groups cannot be inferred."""
        return self._compute_group_rates()

    @cached_property
    def global_rate(self):
        """Positive outcome rate of the whole dataset."""
        return self.target.mean()


class Symptom(Component):
    """A bias symptom of a feature."""

    def is_applicable(self, context):
        """Whether the symptom can be computed on this feature."""
        return True

    @abstractmethod
    def compute(self, context):
        """
        Compute the symptom on a feature to which it is applicable.

        Args:
            context (SymptomContext): The feature and the target.

        Returns:
            float | None: The value, or None if it cannot be computed.
        """


class NumericSymptom(Symptom):
    """A symptom defined only on numeric features."""

    def is_applicable(self, context):
        return context.is_numeric


class GroupSymptom(Symptom):
    """A symptom that compares the unprivileged and the privileged group of a feature."""

    def is_applicable(self, context):
        return context.group_rates is not None


symptom_registry = Registry('symptom', Symptom, 'analysis.symptoms')
