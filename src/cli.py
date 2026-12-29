"""Command-line interface for FADE.

The interactive entry point remains available through ``src/main.py`` and when
``fade`` is invoked without a subcommand.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from cli_config import load_json, resolve_config
from data.loader import load_dataset
from data.preprocessor import DataPreprocessor
from pipeline import FadePipeline
from statistical_analysis.run_analysis_rq1 import main as run_statistical_analysis

DATA_PATH = Path(__file__).resolve().parent.parent / "data"


def _parser():
    parser = argparse.ArgumentParser(prog="fade", description="Fairness Assessment under Dataset Evolution")
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run", help="run mutation experiments on a dataset")
    _add_common_options(run, include_dataset=True)
    analyze = commands.add_parser("analyze", help="analyze result files in an output directory")
    analyze.add_argument("--output", default=None, help="results directory (default: results)")
    return parser


def _add_common_options(parser, include_dataset=False):
    parser.add_argument("--config", help="JSON configuration file")
    if include_dataset:
        parser.add_argument("--dataset", help="CSV file name in data/")
        parser.add_argument("--target", help="target column")
        parser.add_argument("--positive-label", type=int, dest="positive_label", help="positive target label")
        parser.add_argument("--seed", type=int, help="random seed; omitted means generate one")
        parser.add_argument("--output", help="results directory (default: results)")
        parser.add_argument("--operators", nargs="*", help="operator names")
        parser.add_argument("--symptoms", nargs="*", help="symptom names")
        parser.add_argument("--operator-params", type=_json_argument, help="operator parameters as a JSON object")
        parser.add_argument("--ignore-features", nargs="*", help="features to exclude")


def _json_argument(value):
    import json
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"invalid JSON object: {error.msg}") from error
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("operator parameters must be a JSON object")
    return parsed


def _run(config):
    dataset_path = DATA_PATH / config.dataset
    df_raw = load_dataset(str(dataset_path))
    preprocessor = DataPreprocessor()
    df, info = preprocessor.clean_data_only(
        df_raw, dataset_name=config.dataset, ignored_features=config.ignore_features)
    if config.target not in df.columns:
        raise ValueError(f"The target attribute '{config.target}' does not exist in the dataset.")
    if config.operators == []:
        raise ValueError("Select at least one mutation operator.")
    if config.symptoms == []:
        raise ValueError("Select at least one symptom.")
    pipeline = FadePipeline(config.operators, config.symptoms, config.operator_params, seed=config.seed)
    if config.ignore_features is None:
        ignored_features = preprocessor.config.get(config.dataset, preprocessor.config.get("default", {})) \
            .get("ignore_features", [])
    else:
        ignored_features = config.ignore_features

    output_path = Path(config.output).expanduser()
    if not output_path.is_absolute() and config.output == "results":
        output_path = Path(__file__).resolve().parent.parent / "results"
    output_path.mkdir(parents=True, exist_ok=True)
    pipeline.run(df, config.dataset, config.target, config.positive_label, output_path=output_path)
    _save_effective_config(config, pipeline, ignored_features, output_path)
    return info


def _save_effective_config(config, pipeline, ignored_features, output_path):
    """Save the fully resolved run configuration without affecting CSV analysis."""
    effective = {
        "dataset": config.dataset,
        "target": config.target,
        "positive_label": config.positive_label,
        "seed": pipeline.effective_seed,
        "output": str(output_path.resolve()),
        "operators": [operator.name for operator in pipeline.operators],
        "symptoms": [symptom.name for symptom in pipeline.symptoms],
        "operator_params": {
            operator.name: dict(operator.params) for operator in pipeline.operators
        },
        "ignore_features": list(ignored_features or []),
    }
    dataset_stem = Path(config.dataset).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = output_path / f"fade_config_{dataset_stem}_{timestamp}.json"
    with path.open("w", encoding="utf-8") as config_file:
        json.dump(effective, config_file, indent=2)
        config_file.write("\n")
    print(f"\n✓ Effective configuration saved: {path}")
    return path


def _interactive():
    from main import main as interactive_main
    return interactive_main()


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        return _interactive()
    try:
        if args.command == "analyze":
            output = args.output or "results"
            output_path = Path(output).expanduser()
            if not output_path.is_absolute() and output == "results":
                output_path = Path(__file__).resolve().parent.parent / "results"
            if not output_path.exists():
                raise FileNotFoundError(f"Results directory does not exist: {output_path}")
            if not output_path.is_dir():
                raise ValueError(f"Results path is not a directory: {output_path}")
            return run_statistical_analysis(output_path)
        file_values = load_json(args.config) if args.config else None
        cli_values = {key: getattr(args, key, None) for key in (
            "dataset", "target", "positive_label", "seed", "output", "operators", "symptoms",
            "operator_params", "ignore_features")}
        _run(resolve_config(file_values, cli_values))
        return 0
    except (FileNotFoundError, NotImplementedError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
