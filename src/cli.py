"""Command-line interface for FADE.

The interactive entry point remains available through ``src/main.py`` and when
``fade`` is invoked without a subcommand.
"""

import argparse
from pathlib import Path

from cli_config import load_json, resolve_config
from data.loader import load_dataset
from data.preprocessor import DataPreprocessor
from pipeline import FadePipeline

DATA_PATH = Path(__file__).resolve().parent.parent / "data"


def _parser():
    parser = argparse.ArgumentParser(prog="fade", description="Fairness Assessment under Dataset Evolution")
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run", help="run mutation experiments on a dataset")
    _add_common_options(run, include_dataset=True)
    analyze = commands.add_parser("analyze", help="analyze result files in an output directory")
    analyze.add_argument("--output", default=None, help="results directory (final support is added in phase 2C)")
    return parser


def _add_common_options(parser, include_dataset=False):
    parser.add_argument("--config", help="JSON configuration file")
    if include_dataset:
        parser.add_argument("--dataset", help="CSV file name in data/")
        parser.add_argument("--target", help="target column")
        parser.add_argument("--positive-label", type=int, dest="positive_label", help="positive target label")
        parser.add_argument("--seed", type=int, help="random seed (propagation is phase 2B)")
        parser.add_argument("--output", help="results directory (custom paths are phase 2C)")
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
    if config.output != "results":
        raise NotImplementedError("custom output directories are scheduled for CR-02 phase 2C")
    print("Warning: seed propagation is scheduled for CR-02 phase 2B; the seed is validated but not applied yet.")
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
    pipeline = FadePipeline(config.operators, config.symptoms, config.operator_params)
    pipeline.run(df, config.dataset, config.target, config.positive_label)
    return info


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
            if args.output not in (None, "results"):
                raise NotImplementedError("custom analyze output is scheduled for CR-02 phase 2C")
            raise NotImplementedError("fade analyze integration is scheduled for CR-02 phase 2C")
        file_values = load_json(args.config) if args.config else None
        cli_values = {key: getattr(args, key, None) for key in (
            "dataset", "target", "positive_label", "seed", "output", "operators", "symptoms",
            "operator_params", "ignore_features")}
        return _run(resolve_config(file_values, cli_values))
    except (FileNotFoundError, NotImplementedError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
