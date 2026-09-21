r"""Command line interface.

Examples::

    python main.py quality  --config configs/rener/dam.yaml
    python main.py train    --config configs/rener/ida1.yaml \
        --config configs/models/lstm.yaml
    python main.py backtest --config configs/rener/ida3.yaml \
        --config configs/models/lear.yaml backtest.refit_every_days=7
    python main.py predict  --run runs/<train run> --date 2025-05-31
    python main.py tune     --config configs/rener/dam.yaml \
        --config configs/models/lstm.yaml \
        --config configs/tuning/lstm.yaml
    python main.py pretrain --config configs/utsd/pretrain_lstm.yaml
    python main.py compare  --run runs/<run A> --run B=runs/<run B>

Trailing ``key=value`` arguments override configuration values.
"""

import argparse
import datetime as dt
import logging
from collections.abc import Sequence
from pathlib import Path

from tsre.config import load_config
from tsre.errors import TSREError
from tsre.utils.log_setup import configure_logging

logger = logging.getLogger(__name__)

EXIT_ERROR = 2
EXIT_INTERRUPTED = 130


def _date(value: str) -> dt.date:
    """Parse a delivery day argument.

    Args:
        value: ISO date.

    Returns:
        The parsed date.

    Raises:
        argparse.ArgumentTypeError: If the value is not an ISO date.
    """
    try:
        return dt.date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected YYYY-MM-DD") from error


def _labelled_run(value: str) -> tuple[str | None, Path]:
    """Parse a ``PATH`` or ``LABEL=PATH`` run argument.

    Args:
        value: Command line value.

    Returns:
        Optional label and run directory.
    """
    label, separator, path = value.partition("=")
    if not separator:
        return None, Path(value)
    return label, Path(path)


def _compare(args: argparse.Namespace) -> None:
    """Run the compare command.

    Args:
        args: Parsed command line arguments.
    """
    from tsre.evaluation.compare import (
        compare_runs,
        comparison_markdown,
        price_unit,
        write_figures,
    )
    from tsre.utils.runtime import write_json

    evaluation = compare_runs(args.run, args.reference)
    markdown = comparison_markdown(evaluation, args.title)
    if args.figures is not None:
        unit = price_unit(args.run[0][1])
        names = write_figures(evaluation, args.figures, unit)
        markdown += (
            "\n"
            + "\n".join(
                f"![{name.removesuffix('.png').replace('_', ' ')}]"
                f"({args.figures.name}/{name})"
                for name in names
            )
            + "\n"
        )
    if args.output is None:
        print(markdown)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    write_json(args.output.with_suffix(".json"), evaluation)
    logger.info("Wrote %s", args.output)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser.

    Returns:
        The parser with one sub-command per pipeline step.
    """
    parser = argparse.ArgumentParser(
        prog="tsre",
        description="Electricity price forecasting pipeline.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "quality": "Report coverage, gaps and outliers of the data.",
        "train": "Fit on a chronological split and evaluate on test days.",
        "backtest": "Walk-forward evaluation against benchmarks.",
        "tune": "Search hyperparameters on the validation split.",
        "pretrain": "Pretrain a neural network on UTSD series.",
    }
    for name, help_text in descriptions.items():
        command = commands.add_parser(
            name, help=help_text, description=help_text
        )
        command.add_argument(
            "--config",
            required=True,
            type=Path,
            action="append",
            help="configuration file, repeat to merge several files in order",
        )
        command.add_argument(
            "overrides", nargs="*", help="key=value overrides"
        )
    predict = commands.add_parser(
        "predict",
        help="Forecast a delivery day with a trained model.",
        description="Forecast a delivery day with a trained model.",
    )
    predict.add_argument(
        "--run", required=True, type=Path, help="train run directory"
    )
    predict.add_argument(
        "--date", required=True, type=_date, help="delivery day"
    )
    predict.add_argument("--output", type=Path, help="CSV destination")
    predict.add_argument("overrides", nargs="*", help="key=value overrides")
    compare = commands.add_parser(
        "compare",
        help="Compare backtest runs of one target on common slots.",
        description="Compare backtest runs of one target on common slots.",
    )
    compare.add_argument(
        "--run",
        required=True,
        action="append",
        type=_labelled_run,
        help="run directory, optionally LABEL=PATH, repeat per run",
    )
    compare.add_argument("--reference", help="reference forecast name")
    compare.add_argument("--title", default="Comparison", help="table title")
    compare.add_argument("--output", type=Path, help="Markdown destination")
    compare.add_argument(
        "--figures", type=Path, help="directory receiving the figures"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface.

    Args:
        argv: Arguments without the program name, ``sys.argv`` if
            ``None``.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    configure_logging("INFO")
    try:
        if args.command == "compare":
            _compare(args)
            return 0
        if args.command == "predict":
            from tsre.pipeline import run_predict

            run_predict(args.run, args.date, args.output, args.overrides)
            return 0
        config = load_config(args.config, args.overrides)
        configure_logging(config.experiment.log_level)
        if args.command == "tune":
            from tsre.tuning import run_tune

            run_tune(config)
            return 0
        from tsre import pipeline

        handlers = {
            "quality": pipeline.run_quality,
            "train": pipeline.run_train,
            "backtest": pipeline.run_backtest,
            "pretrain": pipeline.run_pretrain,
        }
        handlers[args.command](config)
        return 0
    except TSREError as error:
        logger.error("%s: %s", type(error).__name__, error)
        return EXIT_ERROR
    except KeyboardInterrupt:
        logger.error("Interrupted.")
        return EXIT_INTERRUPTED
