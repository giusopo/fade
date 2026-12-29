import pandas as pd
import os
from datetime import datetime


def export_streamlined_results(results, file_path, results_dir=None):
    """Export results using the new streamlined symptom-based CSV format."""
    if not results:
        print("No results to export.")
        return
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    
    # Transform results to new streamlined format
    streamlined_results = []
    
    for result in results:
        # Extract pre and post symptoms
        pre_symptoms = {k.replace('pre_', ''): v for k, v in result.items() if k.startswith('pre_')}
        post_symptoms = {k.replace('post_', ''): v for k, v in result.items() if k.startswith('post_')}
        
        # Create one row per symptom
        for symptom_name in pre_symptoms.keys():
            if symptom_name in post_symptoms:
                pre_value = pre_symptoms[symptom_name]
                post_value = post_symptoms[symptom_name]
                
                # Skip if either value is None
                if pre_value is None or post_value is None:
                    continue
                
                streamlined_entry = {
                    'column': result['mutation_source_feature'],
                    'dataset': result['dataset'],
                    'column_type': result['mutation_source_feature_type'],
                    'mutation_type': result['mutation_type'],
                    'is_sensitive': False,  # This field doesn't exist in the result dict, setting to False
                    'sensitive_attr_analyzed': result['sensitive_attr_analyzed'],
                    'symptom_name': symptom_name,
                    'pre_symptom_value': pre_value,
                    'post_symptom_value': post_value,
                    'symptom_difference': post_value - pre_value,
                    'symptom_abs_difference': abs(post_value - pre_value),
                    'symptom_percent_change': ((post_value - pre_value) / pre_value * 100) if pre_value != 0 else 0
                }
                
                streamlined_results.append(streamlined_entry)
    
    # Export streamlined results
    if streamlined_results:
        streamlined_df = pd.DataFrame(streamlined_results)
        
        if results_dir is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            results_dir = os.path.join(current_dir, '..', '..', 'results')
        os.makedirs(results_dir, exist_ok=True)
        
        results_filename = os.path.join(results_dir, f'results_{file_path.replace(".csv", "")}_{timestamp}.csv')
        streamlined_df.to_csv(results_filename, index=False)
        print(f"\n✓ Streamlined results exported: {results_filename}")
        return results_filename
    
    return None
