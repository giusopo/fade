import pandas as pd

from analysis.symptom import GroupRates, SymptomContext, symptom_registry


class SymptomCalculator:
    """
    Computes the bias symptoms of the features of a dataset.
    """

    def __init__(self, df: pd.DataFrame, target_attribute: str, positive_label: int = 1,
                 symptoms=None, rng_factory=None):
        """
        Args:
            df: The dataset; the calculator works on a copy.
            target_attribute: The target (outcome) column.
            positive_label: The value of the target entered as positive outcome.
            symptoms: The Symptom instances to compute; by default, all those
                in the registry.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")
        
        if target_attribute not in df.columns:
            raise ValueError(f"Target attribute '{target_attribute}' not found in DataFrame columns")
        
        self.df = df.copy()
        self.target_attribute = target_attribute
        self.positive_label = positive_label
        self.symptoms = symptom_registry.create() if symptoms is None else symptoms
        self.rng_factory = rng_factory

    def infer_group_conditions(self, feature_name: str) -> tuple[str, str]:
        """
        Infer unprivileged and privileged groups based on target label Y.
        """
        if feature_name not in self.df.columns:
            raise ValueError(f"Feature '{feature_name}' not found.")
            
        feature_series = self.df[feature_name]
        y_series = self.df[self.target_attribute]
        
        # Determine if binary/categorical or continuous
        # Heuristic: < 20 unique values -> Categorical/Binary
        is_numeric = pd.api.types.is_numeric_dtype(feature_series)
        unique_count = feature_series.nunique()
        
        # Logic 1: Numerical Features (Continuous)
        if is_numeric and unique_count > 20: 
            # Split at Median
            median_val = feature_series.median()
            
            # Groups: <= Median and > Median
            mask_low = feature_series <= median_val
            mask_high = feature_series > median_val
            
            if mask_low.sum() == 0 or mask_high.sum() == 0:
                 return None, None # Cannot split

            rate_low = y_series[mask_low].mean() if mask_low.sum() > 0 else 0
            rate_high = y_series[mask_high].mean() if mask_high.sum() > 0 else 0
            
            # Unprivileged = Lower Rate
            if rate_low < rate_high:
                return f"`{feature_name}` <= {median_val}", f"`{feature_name}` > {median_val}"
            else:
                return f"`{feature_name}` > {median_val}", f"`{feature_name}` <= {median_val}"
                
        # Logic 2: Categorical / Binary / Textual
        else:
            # Calculate positive rate for every category
            # Ensure we handle all valid categories present in data
            means = self.df.groupby(feature_name)[y_series.name].mean()
            
            if means.empty:
                return None, None
                
            # Lowest rate = Unprivileged
            unprivileged_cat = means.idxmin()
            # Highest rate = Privileged
            privileged_cat = means.idxmax()
            
            if unprivileged_cat == privileged_cat:
                return None, None # No disparity found or only 1 category
                
            # Quote strings if needed
            def format_val(val):
                return f"'{val}'" if isinstance(val, str) else val
                
            return f"`{feature_name}` == {format_val(unprivileged_cat)}", f"`{feature_name}` == {format_val(privileged_cat)}"

    def _get_groups(self, unpriv_query, priv_query):
        """Helper to get dataframes for groups."""
        try:
            unpriv_df = self.df.query(unpriv_query)
            priv_df = self.df.query(priv_query)
            return unpriv_df, priv_df
        except Exception:
            return pd.DataFrame(), pd.DataFrame()

    def _positive_rate(self, group_df):
        """Mean of the target in a group, 0 if the group is empty."""
        return group_df[self.target_attribute].mean() if len(group_df) > 0 else 0.0

    def _calculate_group_rates(self, feature_name):
        """Positive outcome rates of the groups inferred for a feature, None if there are no groups."""
        unpriv_query, priv_query = self.infer_group_conditions(feature_name)
        if not (unpriv_query and priv_query):
            return None
        unpriv_df, priv_df = self._get_groups(unpriv_query, priv_query)
        return GroupRates(self._positive_rate(unpriv_df), self._positive_rate(priv_df))

    def calculate_symptoms_for_feature(self, feature_name: str) -> dict:
        """
        Calculate the symptoms of a feature.

        Returns:
            The value of each symptom by name; None for the symptoms that are
            not applicable to the feature or cannot be computed.
        """
        rng = self.rng_factory(feature_name) if self.rng_factory else None
        context = SymptomContext(self.df[feature_name], self.df[self.target_attribute], self.positive_label,
                                 lambda: self._calculate_group_rates(feature_name), rng=rng)
        return {symptom.name: symptom.compute(context) if symptom.is_applicable(context) else None
                for symptom in self.symptoms}
