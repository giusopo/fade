import os
from pathlib import Path

from cli_config import FadeConfig, save_effective_config
from data.loader import load_dataset
from data.preprocessor import DataPreprocessor
from pipeline import RESULTS_PATH, FadePipeline
from utils.console_report import use_utf8_output

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


def main():
    """Ask for dataset, target and positive label, then run the pipeline on the cleaned dataset."""
    use_utf8_output()

    # All the registered operators and symptoms, with the default parameters
    pipeline = FadePipeline()
    preprocessor = DataPreprocessor()

    # --- 1. Load and Clean Dataset ---
    dataset_name = input("Enter the name of the CSV data set to be analyzed (placed in the data folder): ")

    try:
        df_raw = load_dataset(os.path.join(DATA_PATH, dataset_name))
        print(f"Loaded dataset with {len(df_raw)} rows and {len(df_raw.columns)} columns")
    except (FileNotFoundError, ValueError) as e:
        print(f"Error loading dataset: {e}")
        exit(1)

    # Apply only missing value removal and feature exclusion (keep raw format for mutations)
    df_cleaned, preprocessing_info = preprocessor.clean_data_only(df_raw, dataset_name=dataset_name)
    print(f"After cleaning (dropped features + missing values): {len(df_cleaned)} rows and {len(df_cleaned.columns)} columns")

    if preprocessing_info['features_ignored'] > 0:
        print(f"  - Ignored/Dropped {preprocessing_info['features_ignored']} features based on configuration.")

    # --- 2. User Input for Target Attribute and Positive Label ---
    print("\nColumns in the dataset:")
    for col in df_cleaned.columns:
        print(f"- {col}")

    target_attribute = input("\nEnter the name of the target attribute (outcome variable): ")

    if target_attribute not in df_cleaned.columns:
        raise ValueError(f"The target attribute '{target_attribute}' does not exist in the dataset.")

    try:
        positive_label = int(input(f"Enter the positive label value for '{target_attribute}' (e.g., 1 for binary classification): "))
    except ValueError:
        print("Invalid input for positive label. Using default: 1")
        positive_label = 1  # Default value

    # --- 3. Run the Experiments and Export the Results ---
    outcome = pipeline.run(df_cleaned, dataset_name, target_attribute, positive_label)
    if outcome.results:
        config = FadeConfig(dataset_name, target_attribute, positive_label)
        save_effective_config(config, pipeline, preprocessor.configured_ignored_features(dataset_name),
                              Path(RESULTS_PATH))


if __name__ == '__main__':
    main()
