import os


def create_feature_directory_structure(base_results_path, feature_name, timestamp):
    """Create dedicated subfolder for each feature."""
    feature_dir = os.path.join(base_results_path, f"feature_{feature_name}_{timestamp}")
    os.makedirs(feature_dir, exist_ok=True)
    return feature_dir
