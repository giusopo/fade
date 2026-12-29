"""FADE's experiment pipeline: mutates each feature and measures the effect on the bias symptoms."""

from __future__ import annotations
import os
import numbers
from dataclasses import dataclass, field

from analysis.symptom import symptom_registry
from analysis.symptom_calculator import SymptomCalculator
from mutation.mutation_operator import operator_registry
from utils.analysis_helpers import get_column_type
from utils.console_report import print_closing_message, print_summary, print_symptom_changes, print_title
from utils.dataset_export import export_transformed_datasets
from utils.result_handlers import export_streamlined_results
from randomness import generator, random_seed

RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')


@dataclass
class PipelineOutcome:
    """
    What the experiments on a dataset produced.

    Attributes:
        features (list[str]): The features, both mutated and analyzed.
        results (list[dict]): One entry per (mutated feature, operator, analyzed
            feature), in the format of ``export_streamlined_results``.
        transformed_datasets (list[dict]): One mutated dataset per experiment, in
            the format of ``export_transformed_datasets``.
    """
    features: list
    results: list = field(default_factory=list)
    transformed_datasets: list = field(default_factory=list)
    seed: int | None = None


class FadePipeline:
    """
    Applies the mutation operators to each feature of a dataset and compares
    the bias symptoms of all the features before and after each mutation.

    Operators and symptoms come from their registries: the pipeline does not
    know them by name.
    """

    def __init__(self, operators=None, symptoms=None, operator_params=None, seed=None):
        """
        Args:
            operators (Iterable[str] | None): Names of the mutation operators to
                apply; None means all the registered ones.
            symptoms (Iterable[str] | None): Names of the symptoms to compute;
                None means all the registered ones.
            operator_params (dict[str, dict] | None): Parameters by operator
                name, e.g. ``{'scale_values': {'percentage': 30}}``. Those that
                are missing keep their default value.

        Raises:
            ValueError: If a name or a parameter is not valid.
        """
        self.operators = operator_registry.create(operators, operator_params)
        self.symptoms = symptom_registry.create(symptoms)
        if seed is not None and (not isinstance(seed, numbers.Integral)
                                 or isinstance(seed, bool) or seed < 0):
            raise ValueError("seed must be a non-negative integer")
        self.seed = int(seed) if seed is not None else random_seed()
        self.effective_seed = self.seed

    def run(self, df, dataset_name, target_attribute, positive_label=1, output_path=None):
        """
        Run the experiments, print the summary and export the results.

        Args:
            df (pd.DataFrame): The cleaned dataset, which is not modified.
            dataset_name (str): Name of the CSV file, written in the results.
            target_attribute (str): The outcome column, excluded from mutations.
            positive_label (int): The positive value of the target.

        Returns:
            PipelineOutcome: The exported results and datasets.
        """
        outcome = self.run_experiments(df, dataset_name, target_attribute, positive_label)
        results_path = output_path or RESULTS_PATH
        os.makedirs(results_path, exist_ok=True)
        print(f"Using seed: {self.seed}")
        print_summary(len(outcome.features), len(outcome.transformed_datasets), len(outcome.results))

        if outcome.results:
            export_streamlined_results(outcome.results, dataset_name, results_dir=results_path)
            export_transformed_datasets(outcome.transformed_datasets, dataset_name, results_path)
            print("\n✓ Analysis results exported to CSV.")
        else:
            print("\nNo results to export (analysis might have failed or found no applicable operations).")

        print_closing_message()
        return outcome

    def run_experiments(self, df, dataset_name, target_attribute, positive_label=1):
        """
        Run the experiments without exporting anything (arguments as in ``run``).

        An experiment is a pair (feature, applicable operator). If one fails, the
        error is printed and the next one starts.

        Returns:
            PipelineOutcome: The results of the experiments.
        """
        print_title("FAIRNESS ROBUSTNESS ANALYSIS FRAMEWORK\n"
                    "Sequential Feature Analysis - All applicable operators applied to all features")

        # Every feature is mutated and is also analyzed as potential sensitive attribute
        features = [col for col in df.columns if col != target_attribute]
        outcome = PipelineOutcome(features, seed=self.seed)

        def calculator_for(dataset, scope):
            return SymptomCalculator(
                dataset, target_attribute, positive_label, self.symptoms,
                rng_factory=lambda feature: generator(self.seed, *scope, feature))

        baseline_symptoms = self._calculate_baseline(calculator_for(df, ("baseline",)), features)

        print(f"\nInitiating mutation analysis on {len(features)} features...")
        print(f"Target attribute '{target_attribute}' is excluded from mutations.")

        for feature in features:
            print(f"\n{'='*60}")
            print(f"Processing feature for mutation: '{feature}'")
            print(f"{'='*60}")

            operators = [operator for operator in self.operators if operator.supports(df[feature])]
            print(f"Applicable operators for '{feature}': {[operator.name for operator in operators]}")

            for operator in operators:
                print(f"\n  Applying {operator.name} to '{feature}'...")
                try:
                    self._run_experiment(df, dataset_name, feature, operator, calculator_for,
                                         baseline_symptoms, outcome)
                except Exception as e:
                    print(f"    Error applying {operator.name} to '{feature}': {e}")

        return outcome

    @staticmethod
    def _calculate_baseline(calculator, features):
        """Symptoms of each feature on the original dataset."""
        print(f"\nCalculating baseline symptoms for {len(features)} potential sensitive attributes...")
        baseline_symptoms = {}
        for feature in features:
            print(f"  - Processing baseline for feature: '{feature}'")
            baseline_symptoms[feature] = calculator.calculate_symptoms_for_feature(feature)
        return baseline_symptoms

    def _run_experiment(self, df, dataset_name, feature, operator, calculator_for, baseline_symptoms, outcome):
        """Mutate a feature with an operator and add the symptoms of all the features to the outcome."""
        df_mutated = operator.apply(df, feature, generator(self.seed, "operator", feature, operator.name))
        print(f"    Mutation '{operator.name}' applied successfully to '{feature}'.")
        outcome.transformed_datasets.append({
            'column': feature,
            'mutation': operator.name,
            'data': df_mutated
        })

        calculator = calculator_for(df_mutated, ("post", feature, operator.name))
        print(f"\n  Analyzing impact on {len(outcome.features)} potential sensitive attributes:")
        for sensitive_feature in outcome.features:
            pre_symptoms = baseline_symptoms[sensitive_feature]
            post_symptoms = calculator.calculate_symptoms_for_feature(sensitive_feature)
            outcome.results.append({
                'mutation_source_feature': feature,
                'dataset': dataset_name,
                'mutation_source_feature_type': get_column_type(df[feature]),
                'mutation_type': operator.name,
                'sensitive_attr_analyzed': sensitive_feature,
                'sensitive_attr_type': get_column_type(df[sensitive_feature]),
                **{f'pre_{name}': value for name, value in pre_symptoms.items()},
                **{f'post_{name}': value for name, value in post_symptoms.items()}
            })
            print_symptom_changes(sensitive_feature, pre_symptoms, post_symptoms)
