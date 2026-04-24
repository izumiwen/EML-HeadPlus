from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def build_note_markdown(
    run_name: str,
    created_at: str,
    status: str,
    objective: str,
    hypothesis: str,
    config_summary: list[str],
    results: list[str],
    observations: list[str],
    next_step: str,
) -> str:
    config_lines = "\n".join(f"- {item}" for item in config_summary)
    result_lines = "\n".join(f"- {item}" for item in results)
    observation_lines = "\n".join(f"- {item}" for item in observations)
    return f"""# {run_name}

## Title

{run_name}

## Date

{created_at}

## Status

{status}

## Objective

{objective}

## Hypothesis

{hypothesis}

## Config Summary

{config_lines}

## What Changed

- Variant-aware EML experiment run.
- YAML-driven execution with automatic artifact persistence.
- Rich progress display enabled during training.

## Results

{result_lines}

## Observations

{observation_lines}

## Next Step

{next_step}
"""


def build_group_note_markdown(
    group_name: str,
    created_at: str,
    objective: str,
    variants: list[str],
    seed_count: int,
    success_summary: list[str],
    failure_modes: list[str],
    observations: list[str],
    next_step: str,
    function_families: list[str] | None = None,
    domain_summary: list[str] | None = None,
    overflow_summary: list[str] | None = None,
    failure_attribution: list[str] | None = None,
    failure_mode_breakdown: list[str] | None = None,
    clip_range_sensitivity: list[str] | None = None,
    tradeoff_interpretation: list[str] | None = None,
    decision_for_anneal_schedule: list[str] | None = None,
    working_clip_window: list[str] | None = None,
    calibration_decision: list[str] | None = None,
    anneal_readiness: list[str] | None = None,
    external_baseline_summary: list[str] | None = None,
    stress_boundary_summary: list[str] | None = None,
) -> str:
    variants_lines = "\n".join(f"- {item}" for item in variants)
    success_lines = "\n".join(f"- {item}" for item in success_summary)
    failure_lines = "\n".join(f"- {item}" for item in failure_modes)
    observation_lines = "\n".join(f"- {item}" for item in observations)
    family_lines = "\n".join(f"- {item}" for item in (function_families or ["-"]))
    domain_lines = "\n".join(f"- {item}" for item in (domain_summary or ["-"]))
    overflow_lines = "\n".join(f"- {item}" for item in (overflow_summary or ["-"]))
    attribution_lines = "\n".join(f"- {item}" for item in (failure_attribution or ["-"]))
    mode_lines = "\n".join(f"- {item}" for item in (failure_mode_breakdown or ["-"]))
    clip_lines = "\n".join(f"- {item}" for item in (clip_range_sensitivity or ["-"]))
    tradeoff_lines = "\n".join(f"- {item}" for item in (tradeoff_interpretation or ["-"]))
    anneal_lines = "\n".join(f"- {item}" for item in (decision_for_anneal_schedule or ["-"]))
    working_clip_lines = "\n".join(f"- {item}" for item in (working_clip_window or ["-"]))
    calibration_lines = "\n".join(f"- {item}" for item in (calibration_decision or ["-"]))
    readiness_lines = "\n".join(f"- {item}" for item in (anneal_readiness or ["-"]))
    external_lines = "\n".join(f"- {item}" for item in (external_baseline_summary or ["-"]))
    stress_lines = "\n".join(f"- {item}" for item in (stress_boundary_summary or ["-"]))
    return f"""# {group_name}

## Date

{created_at}

## Objective

{objective}

## Variants

{variants_lines}

## Function Families

{family_lines}

## Seed Count

{seed_count}

## Success Summary

{success_lines}

## Failure Modes

{failure_lines}

## Domain-hard Summary

{domain_lines}

## Overflow-hard Summary

{overflow_lines}

## Failure Attribution

{attribution_lines}

## Failure Mode Breakdown

{mode_lines}

## Clip Range Sensitivity

{clip_lines}

## Tradeoff Interpretation

{tradeoff_lines}

## Decision for Anneal Schedule

{anneal_lines}

## Working Clip Window

{working_clip_lines}

## Calibration Decision

{calibration_lines}

## Anneal Readiness

{readiness_lines}

## External Baselines

{external_lines}

## Stress Boundary

{stress_lines}

## Key Observations

{observation_lines}

## Next Step

{next_step}
"""


def write_notes_index(notes_dir: Path, runs_dir: Path) -> Path:
    notes_dir.mkdir(parents=True, exist_ok=True)
    cards_dir = notes_dir / "cards"
    groups_dir = notes_dir / "groups"
    cards_dir.mkdir(parents=True, exist_ok=True)
    groups_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted([path for path in runs_dir.iterdir() if path.is_dir() and path.name != "groups"], reverse=True)
    lines = [
        "# Experiment Index",
        "",
        "## Run Cards",
        "",
        "| Run | Date | Status | Note |",
        "| --- | --- | --- | --- |",
    ]
    for run_dir in run_dirs:
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            created_at = metrics.get("created_at", "-")
            status = metrics.get("status", "unknown")
        else:
            created_at = "-"
            status = "unknown"
        note_link = f"./cards/{run_dir.name}.md" if (cards_dir / f"{run_dir.name}.md").exists() else "-"
        lines.append(f"| {run_dir.name} | {created_at} | {status} | [{run_dir.name}]({note_link}) |")

    lines.extend(
        [
            "",
            "## Group Notes",
            "",
            "| Group | Date | Note |",
            "| --- | --- | --- |",
        ]
    )
    for group_note in sorted(groups_dir.glob("*.md"), reverse=True):
        created_at = "-"
        maybe_json = group_note.with_suffix(".json")
        if maybe_json.exists():
            payload = json.loads(maybe_json.read_text(encoding="utf-8"))
            created_at = payload.get("created_at", "-")
        lines.append(f"| {group_note.stem} | {created_at} | [{group_note.stem}](./groups/{group_note.name}) |")

    index_path = notes_dir / "index.md"
    index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return index_path


def sync_cards_from_runs(notes_dir: Path, runs_dir: Path) -> None:
    cards_dir = notes_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    for run_dir in runs_dir.iterdir():
        if not run_dir.is_dir() or run_dir.name == "groups":
            continue
        run_note = run_dir / "note.md"
        if run_note.exists():
            (cards_dir / f"{run_dir.name}.md").write_text(run_note.read_text(encoding="utf-8"), encoding="utf-8")


def write_group_note(notes_dir: Path, group_name: str, markdown: str, payload: dict) -> Path:
    groups_dir = notes_dir / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)
    note_path = groups_dir / f"{group_name}.md"
    json_path = groups_dir / f"{group_name}.json"
    note_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return note_path


def utc_timestamp() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
