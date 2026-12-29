"""Console messages about the experiments and their results."""
import sys

REPORT_THRESHOLD = 0.01  # Smallest change of a symptom that is printed
ALERT_THRESHOLD = 0.1    # Smallest change that is flagged as significant


def use_utf8_output():
    """
    Write the console messages in UTF-8.

    On Windows a redirected output uses the system encoding (e.g. cp1252),
    which lacks some characters of the messages: printing them would raise
    UnicodeEncodeError and lose the experiments.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')


def print_title(title):
    """Print a title between two lines."""
    print("\n" + "="*80)
    print(title)
    print("="*80)


def print_symptom_changes(feature, pre_symptoms, post_symptoms):
    """Print the relevant changes of the symptoms of a feature after a mutation."""
    print(f"    Impact on sensitive feature '{feature}':")
    for name, post_value in post_symptoms.items():
        pre_value = pre_symptoms[name]
        if pre_value is not None and post_value is not None:
            change = post_value - pre_value
            if abs(change) > REPORT_THRESHOLD:
                print(f"      - {name}: {pre_value:.3f} -> {post_value:.3f} (Δ{change:+.3f})")
            if abs(change) > ALERT_THRESHOLD:
                print("        ⚠️  SIGNIFICANT CHANGE detected!")
        elif post_value is not None:
            print(f"      - {name}: (N/A) -> {post_value:.3f}")
        elif pre_value is not None:
            print(f"      - {name}: {pre_value:.3f} -> (N/A)")


def print_summary(num_features, num_mutations, num_results):
    """Print how many experiments and results there are."""
    print_title("ANALYSIS COMPLETE - SUMMARY")
    print("✓ Sequential Feature Analysis completed.")
    print(f"  - {num_features} features were mutated.")
    print(f"  - Impact was analyzed on {num_features} potential sensitive attributes for each mutation.")
    print(f"\nTotal mutations applied: {num_mutations}")
    print(f"Total result entries stored: {num_results}")


def print_closing_message():
    """Print where to find the exported files."""
    print_title("FRAMEWORK EXECUTION COMPLETED SUCCESSFULLY")
    print("Check the '../results/' directory for:")
    print("  - Analysis results CSV file(s).")
    print("  - Transformed datasets (in feature-specific subfolders).")
    print("\nThank you for using the Fairness Robustness Analysis Framework!")
    print("="*80)
