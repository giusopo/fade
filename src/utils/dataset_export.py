import os
from datetime import datetime

from utils.file_utils import create_feature_directory_structure


def export_transformed_datasets(transformed_datasets, dataset_name, results_path):
    """
    Write the mutated datasets as CSV files, in one directory per mutated feature.

    Args:
        transformed_datasets (list[dict]): Mutated datasets, with keys
            ``column``, ``mutation`` and ``data``.
        dataset_name (str): Name of the original CSV file.
        results_path (str): Directory in which the feature directories are created.
    """
    os.makedirs(results_path, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    feature_dirs = {}
    for transformed in transformed_datasets:
        feature = transformed['column']
        if feature not in feature_dirs:
            feature_dirs[feature] = create_feature_directory_structure(results_path, feature, timestamp)
        filename = f"transformed_{dataset_name.replace('.csv', '')}_{feature}_{transformed['mutation']}.csv"
        filepath = os.path.join(feature_dirs[feature], filename)
        transformed['data'].to_csv(filepath, index=False)
        print(f"  Exported: {filepath}")

    print(f"\n✓ All {len(transformed_datasets)} transformed datasets exported in hierarchical structure.")
    print(f"✓ Created {len(feature_dirs)} feature-specific directories.")
