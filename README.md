<a id="readme-top"></a>

<div align="center">
  <h3 align="center">FADE: Fairness Assessment under Dataset Evolution</h3>

  [![Contributors][contributors-shield]][contributors-url]
  [![Forks][forks-shield]][forks-url]
  [![Stargazers][stars-shield]][stars-url]
  [![Issues][issues-shield]][issues-url]
  [![MIT License][license-shield]][license-url]
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
        <li><a href="#configuration">Configuration</a></li>
        <li><a href="#command-line-interface">Command-line interface</a></li>
        <li><a href="#testing">Testing</a></li>
      </ul>
    </li>
    <li><a href="#framework-overview">Framework Overview</a></li>
    <li><a href="#architecture">Architecture</a></li>
    <li><a href="#project-structure">Project Structure</a></li>
    <li><a href="#workflow">Workflow</a></li>
    <li><a href="#mutation-operators">Mutation Operators</a></li>
    <li><a href="#fairness-symptoms">Fairness Symptoms</a></li>
    <li><a href="#extending-fade">Extending FADE</a></li>
    <li><a href="#outputs">Outputs</a></li>
    <li><a href="#statistical-analysis">Statistical Analysis</a></li>
    <li><a href="#results-structure">Results Structure</a></li>
    <li><a href="#limitations--notes">Limitations & Notes</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#contact">Contact</a></li>
  </ol>
</details>

<!-- ABOUT THE PROJECT -->

## About The Project

FADE is a framework designed to identify biases in datasets used for training machine learning (ML) models. By using mutation operators, FADE introduces variations in datasets and evaluates the impact of these changes on fairness metrics.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

This section lists the main technologies used to develop FADE:

- [![Python][python-shield]][python-url]
- [![Pandas][pandas-shield]][pandas-url]
- [![TensorFlow][tensorflow-shield]][tensorflow-url]
- [![Scikit-learn][scikit-learn-shield]][scikit-learn-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->

## Getting Started

Here is an example of how you can set up the project locally.
To get a local copy up and running, follow these simple steps.

### Prerequisites

Use Python 3.12 for the locked environment. The Windows setup below uses the
Python launcher (`py`).

- Place your CSV dataset in `data/` (e.g., `data/adult.csv`).
- Ensure the target/outcome column is present (binary or numeric).
- The framework removes rows with missing values and treats `?` as missing.

### Installation

1. Clone the Repository
2. Create an isolated environment and install dependencies (Windows PowerShell,
   from the repository root):
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
   .\.venv\Scripts\python.exe -m pip install -e .
   .\.venv\Scripts\python.exe -m pip check
   ```

   On macOS/Linux, use the equivalent commands:

   ```bash
   python3.12 -m venv .venv
   .venv/bin/python -m pip install --upgrade pip
   .venv/bin/python -m pip install -r requirements-lock.txt
   .venv/bin/python -m pip install -e .
   .venv/bin/python -m pip check
   ```

   The editable installation registers the `fade` command in `.venv`; invoke
   it after activating the environment or use the environment's executable
   directly (`.venv/Scripts/fade.exe` on Windows, `.venv/bin/fade` on
   macOS/Linux).

   `requirements-lock.txt` records the verified environment; `requirements.txt`
   lists the direct dependencies and compatible version ranges. FADE's current
   dataset analysis does not use TensorFlow, PyTorch, Transformers, Flax,
   tf-keras, SentencePiece, or Matplotlib, so these are not installed.
   pandas is kept on 2.x because the preprocessing expects object string columns.
   WordNet data is downloaded by NLTK on the first framework import; internet
   access is required for that first download.

   Calling the environment's Python directly works even when PowerShell blocks
   `Activate.ps1`; no execution policy changes are needed. In VS Code, select
   `.venv/Scripts/python.exe` as the Python interpreter.

3. Run the Framework (interactive, from the repository root):

   ```powershell
   .\.venv\Scripts\python.exe -X utf8 src/main.py
   ```

   - Enter the dataset file name (e.g., `adult.csv`) when prompted.
   - Enter the `target_attribute` (printed list of columns).
   - Select the `positive_label` (default `1` if unsure).

### Configuration

To exclude specific features (e.g., identifiers) from analysis and mutation, you can configure them in `src/config/dataset_config.json`.

Example:

```json
{
  "dataset_name.csv": {
    "ignore_features": ["id", "name", "irrelevant_column"]
  }
}
```

`src/main.py` applies all the mutation operators with their default parameters
and computes all the symptoms. The CLI and JSON configuration can choose a
subset of them, set ignored features and change the [parameters of the
operators](#mutation-operators). The pipeline can also still be created from
Python code. For example, from the `src/` folder:

```python
from data.loader import load_dataset
from data.preprocessor import DataPreprocessor
from pipeline import FadePipeline

df, _ = DataPreprocessor().clean_data_only(load_dataset("../data/adult.csv"), dataset_name="adult.csv")

pipeline = FadePipeline(
    operators=["scale_values", "add_noise"],              # default: all the registered operators
    symptoms=["Gini Index", "Data Statistical Parity"],   # default: all the registered symptoms
    operator_params={"scale_values": {"percentage": 30}}, # default: the values of each operator
)
pipeline.run(df, "adult.csv", target_attribute="income", positive_label=1)
```

An unknown name or an invalid parameter raises a `ValueError` before any
experiment runs. Operators and symptoms always run in the same order, whatever
the order of the lists.

### Command-line interface

The editable installation provides the `fade` command. The existing
interactive entry point remains available through `src/main.py`.

```bash
fade run --dataset adult.csv --target income --positive-label 1 --seed 67 \
  --output results --operators scale_values add_noise --symptoms "Gini Index"
fade run --config config.example.json
fade analyze --output results
```

The `run` options can be supplied directly, through a JSON file, or both. The
precedence is CLI arguments, JSON values, then application defaults. A relative
or absolute `--output` directory is created when needed. If omitted, the
existing project `results/` directory is used.

The JSON format is:

```json
{
  "dataset": "adult.csv",
  "target": "income",
  "positive_label": 1,
  "seed": 67,
  "output": "results",
  "operators": ["scale_values", "add_noise"],
  "symptoms": ["Gini Index"],
  "operator_params": {"scale_values": {"percentage": 30}},
  "ignore_features": ["fnlwgt", "education.num"]
}
```

After a run, interactive or not, FADE saves a `fade_config_<dataset>_<timestamp>.json` file in the
output directory. It contains the effective seed, selected registry
components, resolved operator defaults and ignored features, and can be passed
back to `fade run --config` to reproduce the experiment.

`--dataset` is the name of a CSV file in `data/`, without its path. `fade run`
and `fade analyze` exit with code 2 and an error message when the configuration
is not valid or when they produce no results.

### Testing

The test suite checks the behaviour of the current version of FADE. It runs
on Windows, Linux and macOS with Python 3.12 and the library versions of
`requirements-lock.txt`.

1. Install the test tools in the same environment:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r tests/requirements.txt
   ```

2. Make sure the WordNet corpus is in the NLTK cache. FADE downloads it on the
   first import, or you can download it once in advance:

   ```powershell
   .\.venv\Scripts\python.exe -c "import nltk; nltk.download('wordnet')"
   ```

3. Run the suite from the repository root (about 10 minutes):

   ```powershell
   .\.venv\Scripts\python.exe -m pytest
   ```

   On Linux and macOS use `.venv/bin/python` instead of
   `.\.venv\Scripts\python.exe`.

The tests never modify FADE's code or the repository: each test works on a
temporary copy of `src/`, `data/` and `results/`. The system tests run
`src/main.py`, the CLI and `run_analysis_rq1.py` through the test harness. The
effective seed is 67 for regression runs, and the pipeline derives independent
NumPy generators for each experiment.

| Folder | Content |
|---|---|
| `tests/unit/` | Unit tests of the components of `src/` (markers `whitebox` and `blackbox`) |
| `tests/integration/` | Integration tests of the three interfaces of the test plan |
| `tests/system/` | System tests of the two use cases, plus the regression tests on the four real datasets (marker `regressione`) |
| `tests/data/` | Synthetic datasets, generated by `tests/data/genera_dataset.py` |
| `tests/baseline/` | Reference outputs of the regression tests |

Useful subsets:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit tests/integration   # seconds
.\.venv\Scripts\python.exe -m pytest -m "not regressione"            # skips the 7-minute regression run
.\.venv\Scripts\python.exe -m pytest -m regressione                  # regression tests only
.\.venv\Scripts\python.exe -m pytest --cov                           # whole suite with statement and branch coverage (.coveragerc)
```

The reference outputs in `tests/baseline/` are regenerated only on purpose,
with the environment variable `FADE_GENERA_BASELINE=1` while running the
regression tests.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Framework Overview

FADE applies a set of mutation operators to each non-target feature and evaluates how these changes affect fairness-related symptoms across all potential sensitive attributes. For every mutation, it computes a baseline (pre-mutation) and post-mutation set of symptoms, then exports a streamlined CSV for statistical analysis and the transformed datasets in a hierarchical structure.

- Focuses on dataset-level fairness characteristics (no model training required).
- Works with both numeric and categorical/textual features.
- Provides automated statistical analysis modules to assess significance.

## Architecture

- `src/data/loader.py`: Loads datasets from CSV.
- `src/data/preprocessor.py`: Required preprocessing:
  - Removes rows with missing values (`?` treated as missing).
  - Drops configured ignored features.
- `src/main.py`: Interactive entry point. Asks for dataset, target and positive label, cleans the dataset and runs the pipeline.
- `src/cli.py`: Non-interactive `fade run` and `fade analyze` commands and output resolution.
- `src/cli_config.py`: JSON loading, validation, CLI > JSON > default precedence and saving of the effective configuration.
- `src/pipeline.py`: `FadePipeline` mutates each feature, compares the symptoms before and after each mutation and exports the results. It gets operators and symptoms from the registries and does not know them by name.
- `src/randomness.py`: Stable seed derivation and independent NumPy generators for experiment scopes.
- `src/registry.py`: `Registry` lists the components of one kind by name. It finds them by importing all the modules of their package and creates the selected ones with their parameters.
- `src/mutation/mutation_operator.py`: `MutationOperator`, the interface of the mutation operators, and their registry.
- `src/mutation/operators/`: The mutation operators, one class per file:
  - Numeric: increment/decrement, scaling.
  - Categorical/Textual: category flip, synonym replacement, noise injection.
- `src/analysis/symptom.py`: `Symptom`, the interface of the bias symptoms, and their registry.
- `src/analysis/symptoms/`: The 13 dataset-level fairness, distribution, and correlation symptoms, one class per file.
- `src/analysis/symptom_calculator.py`: Infers the groups of each feature and computes the selected symptoms.
- `src/utils/result_handlers.py`: Exports streamlined results CSV per dataset.
- `src/utils/dataset_export.py`: Exports the transformed datasets.
- `src/utils/file_utils.py`: Creates the feature-specific directories of the transformed datasets.
- `src/utils/console_report.py`: Prints symptom changes and summaries on the console.
- `src/utils/analysis_helpers.py`: Classifies columns as numeric or categorical.
- `src/statistical_analysis/run_analysis_rq1.py`: Automated statistical analysis evaluating symptom sensitivity (Wilcoxon Signed-Rank Test + rank-biserial effect size with FDR Benjamini-Hochberg adjustment) and Composite Fragility Score (CFS) ranking.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Project Structure

Top-level directories:

- `src/`: Core framework code for dataset-level fairness symptom analysis, mutation application, and statistical testing.
  - `main.py`, `pipeline.py`, `registry.py`: Entry point, experiment pipeline and component registry.
  - `analysis/`: Symptom interface (`symptom.py`), calculator (`symptom_calculator.py`) and one file per symptom (`symptoms/`).
  - `config/`: Configuration files (e.g., `dataset_config.json` for feature exclusion).
  - `data/`: Dataset loading and preprocessing pipelines (`loader.py`, `preprocessor.py`).
  - `mutation/`: Mutation operator interface (`mutation_operator.py`) and one file per operator (`operators/`).
  - `statistical_analysis/`: Automated sensitivity and fragility analysis (`run_analysis_rq1.py`).
  - `utils/`: Result and dataset export, console messages, directory structuring, and column type helper.
- `data/`: Benchmark datasets used by the main framework (`adult.csv`, `bank.csv`, `compas.csv`, `diabetic.csv`).
- `results/`: Outputs produced by `src/main.py` and the statistical analysis pipeline:
  - Streamlined baseline results per dataset (`results_adult.csv`, `results_bank.csv`, `results_compas.csv`, `results_diabetic.csv`) and aggregated `results.csv`.
  - Fragility rankings (`fade_analysis.csv`) and symptom sensitivity statistics (`symptom_sensitivity_results.csv`).
  - Feature-specific folders (`feature_<feature>_<timestamp>/`) containing transformed CSV datasets.
  - Effective run configurations (`fade_config_<dataset>_<timestamp>.json`) created by `fade run` and `src/main.py`.
  - `dataset-RQ2/`: Transformed datasets curated for downstream model fairness evaluation across all benchmark datasets.
- `config.example.json`: Example for `fade run --config`.
- `tests/`: Automated test suite (unit, integration, system and regression tests, synthetic datasets and reference outputs); see [Testing](#testing).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Workflow

1. Load dataset and remove missing values (`clean_data_only`).
2. Read `target_attribute`, `positive_label`, operators, symptoms, seed and output from the CLI/configuration, or prompt for the target and label in interactive mode.
3. Compute baseline symptoms for all features except the target.
4. For each feature:
   - Select the registered mutation operators that support its data type.
   - Apply mutation to the clean dataset.
   - Compute post-mutation symptoms for all potential sensitive attributes using the mutated data.
   - Record per-symptom differences and print a change summary.
5. Export:
   - Streamlined results CSV for statistical analysis.
   - Transformed datasets in hierarchical feature-specific directories.
   - The effective JSON configuration in the output directory.

Notes:

- Change reporting threshold: prints changes when `|Δ| > 0.01`, flags “SIGNIFICANT CHANGE” at `|Δ| > 0.1` (console only; statistical tests use p-values).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Mutation Operators

Implemented in `src/mutation/operators/`, one file per operator with the same name:

| Operator | Columns | What it does | Parameters (default) |
|---|---|---|---|
| `increment_decrement_feature` | numeric | Adds a random variation within ±5% of the feature range to 20% of the rows | `percentage` (20), `range_percentage` (5) |
| `scale_values` | numeric | Multiplies 20% of the rows by a random factor in `[0.8, 1.2]`; preserves integer dtype | `percentage` (20), `min_factor` (0.8), `max_factor` (1.2) |
| `category_flip` | categorical | Reassigns ~15% of the instances of each category to another category | `percentage` (15) |
| `replace_synonyms` | categorical | In 10% of the rows, replaces 15% of the words (at least one) with WordNet synonyms | `row_percentage` (10), `word_percentage` (15) |
| `add_noise` | categorical | Injects from 1 to 3 character-level errors into 10% of the rows; with at most 45 distinct values, all the selected rows of a category get the same error | `percentage` (10), `max_categories` (45), `max_operations` (3) |

Any column that is not numeric counts as categorical. Each operator declares the
column types it supports. The parameters are set as shown in
[Configuration](#configuration).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Fairness Symptoms

Implemented in `src/analysis/symptoms/`, one file per symptom:

- **Distribution/Diversity**:
  - `Gini Index`: Gini coefficient of inequality for category frequency distributions.
  - `Shannon Entropy`: Information entropy of category frequencies.
  - `Simpson Diversity`: Simpson index measuring the probability that two random instances share the same category.
  - `Imbalance Ratio`: Ratio of minimum category count to maximum category count.
  - `Kurtosis`: Measure of distribution tailedness (numeric only).
  - `Skewness`: Measure of distribution asymmetry (numeric only).
- **Relationship to Target**:
  - `Mutual Information`: Dependency between feature and target outcome (via scikit-learn).
  - `Kendall Tau`: Rank correlation between numeric feature and target (numeric only).
- **Ground-Truth Fairness Metrics (Group-based)**:
  - `Data Statistical Parity`: Absolute difference in positive outcome probability between groups $|P(Y=1|\text{Unpriv}) - P(Y=1|\text{Priv})|$.
  - `Unprivileged Positive Probability`: Positive outcome probability in the unprivileged group $P(Y=1|\text{Unpriv})$.
  - `Privileged Positive Probability`: Positive outcome probability in the privileged group $P(Y=1|\text{Priv})$.
  - `Unprivileged Group Unbalance`: Ratio of unprivileged positive rate to the overall positive rate.
  - `Privileged Group Unbalance`: Ratio of privileged positive rate to the overall positive rate.

Group inference: Continuous features (>20 unique values) are split at the median ($\le \text{median}$ vs. $> \text{median}$); categorical/discrete features identify categories with the minimum and maximum positive label rates as unprivileged and privileged respectively.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Extending FADE

To add a mutation operator or a symptom, add one file to `src/mutation/operators/`
or `src/analysis/symptoms/`. No existing file changes: the registry finds the new
class, and its rows appear in the results and in the statistical analysis.

```python
# src/mutation/operators/shift_values.py
from mutation.mutation_operator import NumericOperator, operator_registry


@operator_registry.register
class ShiftValues(NumericOperator):  # MutationOperator: set column_types
    name = 'shift_values'            # unique, written in the results
    default_params = {'percentage': 20, 'amount': 1}

    def _validate_params(self):
        self._check_percentage('percentage')

    def _mutate(self, df, column):   # df is already a copy of the dataset
        rows = self._select_rows(df, self.params['percentage'])
        df.loc[rows, column] += self.params['amount']
        return rows                  # the selected rows
```

```python
# src/analysis/symptoms/maximum.py
from analysis.symptom import NumericSymptom, symptom_registry


@symptom_registry.register
class Maximum(NumericSymptom):       # Symptom: all features; GroupSymptom: features with inferred groups
    name = 'Maximum'

    def compute(self, context):      # a number, or None if it cannot be computed
        return context.feature.max()
```

- Registering a name that already exists raises a `ValueError`.
- An operator takes its randomness from `self._rng`, so that the seed governs it;
  `_select_rows` already does.
- New components run after the existing ones, sorted by name. The `order`
  attribute sets a different position; it matters because all the components
  share the random generators.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Outputs

1. **Streamlined Results CSV (per symptom)**:
   - Path: `<output>/results_{datasetName}_{timestamp}.csv`
   - Columns:
     - `column`, `dataset`, `column_type`, `mutation_type`, `is_sensitive`, `sensitive_attr_analyzed`
     - `symptom_name`, `pre_symptom_value`, `post_symptom_value`
     - `symptom_difference`, `symptom_abs_difference`, `symptom_percent_change`
2. **Transformed Datasets (per mutated feature and operator)**:
   - Path pattern: `<output>/feature_{featureName}_{timestamp}/transformed_{dataset}_{column}_{mutation}.csv`
3. **Statistical Analysis Outputs**:
   - `<output>/results.csv`: Aggregated streamlined results across all datasets.
   - `<output>/fade_analysis.csv`: Composite Fragility Score (CFS) per feature and mutation, identifying high-risk fairness-fragile features.
   - `<output>/symptom_sensitivity_results.csv`: Sensitivity statistics per symptom (Wilcoxon test p-values, FDR-adjusted `p_adj`, rank-biserial effect sizes, and trend directions).

With no custom `--output`, `<output>` is the project's default `results/`
directory. A custom relative or absolute path replaces it for both `fade run`
and `fade analyze`. Regression reference files are kept separately in
`tests/baseline/`; they are not generated in the configured output directory.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Statistical Analysis

Statistical analysis is automated via `src/statistical_analysis/run_analysis_rq1.py`, operating on the streamlined results CSVs. From the command line, use `fade analyze --output <directory>`; running the script without arguments still analyzes the default `results/` directory.

### RQ1 Analysis (FADE)

```bash
.venv/Scripts/python.exe -X utf8 src/statistical_analysis/run_analysis_rq1.py
```

The script automatically executes a two-stage analysis:

1. **Dynamic Aggregation**: Automatically aggregates all `results_*.csv` files in the selected output directory into `<output>/results.csv`.
2. **Part A — Symptom Sensitivity Analysis**:
   - Evaluates which fairness metrics are most reactive under dataset mutations.
   - Applies the non-parametric Wilcoxon Signed-Rank test comparing pre- and post-mutation symptom values across all mutation events.
   - Computes rank-biserial correlation ($r$) as effect size.
   - Adjusts p-values using the Benjamini-Hochberg False Discovery Rate (FDR) procedure ($\alpha = 0.05$) to control for multiple testing.
   - Output: `<output>/symptom_sensitivity_results.csv`.
3. **Part B — Composite Fragility Score (CFS)**:
   - Quantifies the degree of fairness fragility for each dataset feature under mutation.
   - Calculates the Composite Fragility Score based on absolute percentage changes across symptoms (`CFS_Mean`, `CFS_Median`, `Max_Symptom_Change`).
   - Identifies high-risk "fairness-fragile" features (top 20% quantile of reactivity for each dataset).
   - Output: `<output>/fade_analysis.csv`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Results Structure

Outputs are organized under `results/`:

- `results/<dataset>/feature_<feature>/transformed_<dataset>_<column>_<mutation>.csv` (hierarchical transformed datasets)
- `results/dataset-RQ2/<dataset>/transformed_<dataset>_<column>_<mutation>.csv` (transformed sets for downstream model experiments)
- `results/results_<dataset>.csv` (per-dataset streamlined symptom results)
- `results/results.csv` (aggregated multi-dataset results)
- `results/fade_analysis.csv` (feature fragility rankings & CFS scores)
- `results/symptom_sensitivity_results.csv` (symptom sensitivity & Wilcoxon statistical results)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Limitations & Notes

- Preprocessing strictly removes rows with missing values and treats `?` as missing.
- Group inference may fail on degenerate splits (e.g., empty halves); such metrics return `None`.
- Console “SIGNIFICANT CHANGE” uses a heuristic (`|Δ| > 0.1`); statistical significance relies on tests (p-values).
- Symptom calculations are dataset-level (no model predictions required).
- Mutation parameters are configurable from Python code (see [Configuration](#configuration)) but have sensible defaults aligned with dataset realism.
- Reproducible runs require the same dataset, effective configuration, seed and compatible dependency versions. FADE requires Python 3.12; the reference results were generated with the versions of `requirements-lock.txt`, and other versions can change the Mutual Information.
- `replace_synonyms` requires the NLTK WordNet corpus. Download it once with `python -c "import nltk; nltk.download('wordnet')"` before running experiments that use that operator.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- LICENSE -->

## License

Distributed under the MIT License. See `LICENSE` for more information.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTRIBUTING -->

## Contributing

Contributions are what makes the open source community such an amazing place to learn, inspire and create. Any contributions you make will be **very much appreciated**.

If you have a suggestion that could improve this project, please fork the repository and create a pull request. You can also simply open an issue with the ‘enhancement’ tag.
Don't forget to give the project a star! Thanks again!

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m ‘Add some AmazingFeature’`)
4. Push on the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTACT -->

## Contact

Alfonso Cannavale - [LinkedIn](https://www.linkedin.com/in/alfonso-cannavale-62150b229/)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->

[contributors-shield]: https://img.shields.io/github/contributors/alfcan/FADE.svg?style=for-the-badge
[contributors-url]: https://github.com/alfcan/FADE/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/alfcan/FADE.svg?style=for-the-badge
[forks-url]: https://github.com/alfcan/FADE/network/members
[stars-shield]: https://img.shields.io/github/stars/alfcan/FADE.svg?style=for-the-badge
[stars-url]: https://github.com/alfcan/FADE/stargazers
[issues-shield]: https://img.shields.io/github/issues/alfcan/FADE.svg?style=for-the-badge
[issues-url]: https://github.com/alfcan/FADE/issues
[license-shield]: https://img.shields.io/github/license/alfcan/FADE.svg?style=for-the-badge
[license-url]: https://github.com/alfcan/FADE/blob/master/LICENSE
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://www.linkedin.com/in/alfonso-cannavale-62150b229/
[python-shield]: https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54
[python-url]: https://www.python.org/
[pandas-shield]: https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white
[pandas-url]: https://pandas.pydata.org/
[tensorflow-shield]: https://img.shields.io/badge/tensorflow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white
[tensorflow-url]: https://www.tensorflow.org/
[scikit-learn-shield]: https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white
[scikit-learn-url]: https://scikit-learn.org/
