from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .notes import sync_cards_from_runs, write_notes_index
from .trainer import aggregate_group, run_experiment, run_sweep


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EML experiment runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run an experiment from YAML config")
    run_parser.add_argument("--config", required=True, help="Path to YAML config")

    sweep_parser = subparsers.add_parser("sweep", help="Run a multi-seed or multi-variant sweep from YAML config")
    sweep_parser.add_argument("--config", required=True, help="Path to YAML config")

    aggregate_parser = subparsers.add_parser("aggregate", help="Aggregate a run group")
    aggregate_parser.add_argument("--group", required=True, help="Group name to aggregate")

    summarize_parser = subparsers.add_parser("summarize", help="Rebuild the notes index")
    summarize_parser.add_argument("--runs-dir", default="runs", help="Runs directory")
    summarize_parser.add_argument("--notes-dir", default="notes", help="Notes directory")

    index_parser = subparsers.add_parser("index-notes", help="Alias for summarize")
    index_parser.add_argument("--runs-dir", default="runs", help="Runs directory")
    index_parser.add_argument("--notes-dir", default="notes", help="Notes directory")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parent.parent.parent

    if args.command == "run":
        config_path = project_root / args.config if not Path(args.config).is_absolute() else Path(args.config)
        config = load_config(config_path)
        run_experiment(config, config_path, project_root)
        return

    if args.command == "sweep":
        config_path = project_root / args.config if not Path(args.config).is_absolute() else Path(args.config)
        config = load_config(config_path)
        run_sweep(config, config_path, project_root)
        if config.experiment.group_name:
            aggregate_group(config.experiment.group_name, project_root)
        return

    if args.command == "aggregate":
        print(aggregate_group(args.group, project_root))
        return

    if args.command in {"summarize", "index-notes"}:
        runs_dir = project_root / args.runs_dir
        notes_dir = project_root / args.notes_dir
        sync_cards_from_runs(notes_dir, runs_dir)
        index_path = write_notes_index(notes_dir, runs_dir)
        print(index_path)
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
