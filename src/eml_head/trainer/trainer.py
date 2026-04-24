from __future__ import annotations

import csv
import json
import math
import random
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table
from torch import nn

from ..models.baselines import dependency_available, train_kan_baseline, train_pysr_baseline
from ..config import Config
from ..data import DataBundle, build_dataloaders, make_stress_function_name
from ..models.model import build_torch_model, model_descriptor_from_config, model_label_from_config
from ..notes import (
    build_group_note_markdown,
    build_note_markdown,
    sync_cards_from_runs,
    utc_timestamp,
    write_group_note,
    write_notes_index,
)


@dataclass
class RunResult:
    run_dir: Path
    metrics: dict[str, Any]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_run_dir(base_dir: Path, experiment_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = base_dir / f"{timestamp}_{experiment_name}"
    suffix = 0
    while candidate.exists():
        suffix += 1
        candidate = base_dir / f"{timestamp}_{experiment_name}-{suffix}"
    candidate.mkdir(parents=True, exist_ok=False)
    (candidate / "artifacts").mkdir(exist_ok=True)
    return candidate


def _safe_mean(values: list[float | None]) -> float | None:
    usable = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(usable)) if usable else None


def _safe_std(values: list[float | None]) -> float | None:
    usable = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.std(usable)) if usable else None


def _has_finite_core_metrics(row: dict[str, Any]) -> bool:
    for key in ("val_loss_best", "test_loss"):
        value = row.get(key)
        if value is None or not math.isfinite(float(value)):
            return False
    return True


def _evaluate_torch_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    affine: tuple[float, float] | None = None,
) -> tuple[float | None, dict[str, float], np.ndarray | None]:
    model.eval()
    losses = []
    stats_history: list[dict[str, float]] = []
    predictions = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            prediction, stats = model(batch_x)
            if affine is not None:
                prediction = affine[0] * prediction + affine[1]
            if not torch.isfinite(prediction).all():
                return None, stats, None
            loss = criterion(prediction, batch_y)
            if not torch.isfinite(loss):
                return None, stats, None
            losses.append(float(loss.detach().cpu()))
            stats_history.append(stats)
            predictions.append(prediction.detach().cpu().numpy())

    merged_stats = (
        {key: float(np.mean([stats[key] for stats in stats_history if key in stats])) for key in stats_history[0]}
        if stats_history
        else {}
    )
    merged_predictions = np.concatenate(predictions, axis=0) if predictions else None
    return float(np.mean(losses)) if losses else None, merged_stats, merged_predictions


def save_prediction_plot_from_arrays(x: np.ndarray, y: np.ndarray, prediction: np.ndarray | None, output_path: Path) -> None:
    order = np.argsort(x.reshape(-1))
    x_sorted = x.reshape(-1)[order]
    y_sorted = y.reshape(-1)[order]
    pred_sorted = prediction.reshape(-1)[order] if prediction is not None else None

    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(x_sorted, y_sorted, label="target", linewidth=2)
    if pred_sorted is not None:
        finite_mask = np.isfinite(pred_sorted)
        if finite_mask.any():
            axis.plot(x_sorted[finite_mask], pred_sorted[finite_mask], label="prediction", linewidth=2)
    axis.set_title("Prediction vs Target")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    handles, _ = axis.get_legend_handles_labels()
    if handles:
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_loss_plot(train_losses: list[float], val_losses: list[float], output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 4.5))
    if train_losses:
        axis.plot(train_losses, label="train")
    if val_losses:
        axis.plot(val_losses, label="val")
    axis.set_title("Loss Curve")
    axis.set_xlabel("epoch")
    axis.set_ylabel("mse")
    handles, _ = axis.get_legend_handles_labels()
    if handles:
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_distribution_plot(rows: list[dict[str, Any]], key: str, output_path: Path) -> None:
    labels = sorted({row["model_label"] for row in rows})
    fig, axis = plt.subplots(figsize=(9, 4.5))
    values = []
    usable_labels = []
    for label in labels:
        label_values = [row[key] for row in rows if row["model_label"] == label and row.get(key) is not None]
        if label_values:
            values.append(label_values)
            usable_labels.append(label)
    if values:
        axis.boxplot(values, tick_labels=usable_labels)
    axis.set_title(key.replace("_", " ").title())
    axis.set_ylabel(key)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_grouped_bar_plot(
    rows: list[dict[str, Any]],
    group_key: str,
    value_key: str,
    output_path: Path,
    title: str,
    ylabel: str,
) -> None:
    groups = sorted({row[group_key] for row in rows if row.get(group_key) is not None})
    labels = sorted({row["model_label"] for row in rows if row.get("model_label") is not None})
    if not groups or not labels:
        return
    x = np.arange(len(groups))
    width = 0.8 / max(len(labels), 1)
    fig, axis = plt.subplots(figsize=(10, 4.5))
    for index, label in enumerate(labels):
        values = []
        for group in groups:
            subset = [row for row in rows if row.get(group_key) == group and row.get("model_label") == label and row.get(value_key) is not None]
            values.append(float(np.mean([row[value_key] for row in subset])) if subset else 0.0)
        axis.bar(x + (index - (len(labels) - 1) / 2) * width, values, width=width, label=label)
    axis.set_xticks(x, groups)
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_line_plot(
    rows: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    series_keys: list[str],
    output_path: Path,
    title: str,
    ylabel: str,
) -> None:
    if not rows:
        return
    fig, axis = plt.subplots(figsize=(10, 4.5))
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        if row.get(x_key) is None or row.get(y_key) is None:
            continue
        key = tuple(row.get(key_name) for key_name in series_keys)
        grouped.setdefault(key, []).append(row)
    for key, subset in sorted(grouped.items()):
        subset = sorted(subset, key=lambda entry: entry[x_key])
        xs = [entry[x_key] for entry in subset]
        ys = [entry[y_key] for entry in subset]
        label = " / ".join(str(item) for item in key)
        axis.plot(xs, ys, marker="o", label=label)
    axis.set_title(title)
    axis.set_xlabel(x_key.replace("_", " "))
    axis.set_ylabel(ylabel)
    handles, _ = axis.get_legend_handles_labels()
    if handles:
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_success_rate_plot(summary_rows: list[dict[str, Any]], output_path: Path) -> None:
    labels = [row["model_label"] for row in summary_rows]
    rates = [row["success_rate"] for row in summary_rows]
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(labels, rates)
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Success Rate by Model")
    axis.set_ylabel("success rate")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_failure_breakdown_plot(rows: list[dict[str, Any]], output_path: Path) -> None:
    labels = sorted({row["model_label"] for row in rows})
    failure_labels = ["success", "failed_nan", "failed_nonfinite", "failed_exception"]
    counts = {label: [] for label in failure_labels}
    for model_label in labels:
        subset = [row for row in rows if row["model_label"] == model_label]
        for label in failure_labels:
            counts[label].append(sum(1 for row in subset if row["status"] == label))

    x = np.arange(len(labels))
    width = 0.2
    fig, axis = plt.subplots(figsize=(10, 4.5))
    for index, label in enumerate(failure_labels):
        axis.bar(x + (index - 1.5) * width, counts[label], width=width, label=label)
    axis.set_xticks(x, labels)
    axis.set_title("Failure Breakdown by Model")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _dataset_tensors(loader: torch.utils.data.DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    dataset = loader.dataset
    if not isinstance(dataset, torch.utils.data.TensorDataset):
        raise TypeError("Expected TensorDataset-backed loader for refinement/calibration.")
    return dataset.tensors


def _split_tensors(data: DataBundle, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    if split == "train":
        return _dataset_tensors(data.train_loader)
    if split == "val":
        return _dataset_tensors(data.val_loader)
    if split == "trainval":
        train_x, train_y = _dataset_tensors(data.train_loader)
        val_x, val_y = _dataset_tensors(data.val_loader)
        return torch.cat([train_x, val_x], dim=0), torch.cat([train_y, val_y], dim=0)
    raise ValueError(f"Unsupported calibration split: {split}")


def _predict_tensor(model: nn.Module, x: torch.Tensor, batch_size: int) -> tuple[np.ndarray | None, dict[str, float]]:
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, torch.zeros_like(x)), batch_size=batch_size, shuffle=False)
    predictions = []
    stats_history: list[dict[str, float]] = []
    model.eval()
    with torch.no_grad():
        for batch_x, _ in loader:
            prediction, stats = model(batch_x)
            if not torch.isfinite(prediction).all():
                return None, stats
            predictions.append(prediction.detach().cpu().numpy())
            stats_history.append(stats)
    merged_stats = (
        {key: float(np.mean([stats[key] for stats in stats_history if key in stats])) for key in stats_history[0]}
        if stats_history
        else {}
    )
    return np.concatenate(predictions, axis=0) if predictions else None, merged_stats


def _solve_affine_calibration(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
) -> dict[str, Any]:
    prediction, _ = _predict_tensor(model, x, batch_size)
    if prediction is None:
        return {"enabled": True, "completed": False, "failure": "nonfinite_prediction"}
    design = np.concatenate([prediction, np.ones_like(prediction)], axis=1)
    target = y.detach().cpu().numpy()
    coeffs, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    return {
        "enabled": True,
        "completed": True,
        "a": float(coeffs[0, 0]),
        "b": float(coeffs[1, 0]),
    }


def _run_refinement(model: nn.Module, data: DataBundle, config: Config, criterion: nn.Module) -> dict[str, Any]:
    if config.model.family.lower() != "eml":
        return {"enabled": False}
    if not config.refinement.enabled or config.model.variant == "raw":
        return {"enabled": False}

    train_x, train_y = _dataset_tensors(data.train_loader)
    losses: list[float] = []
    if config.model.variant in {"stable", "anneal", "softclip", "safeexp"}:
        model.set_manual_clip(config.refinement.final_clip)

    if config.refinement.warm_restart_epochs > 0:
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=config.refinement.warm_restart_lr)
        for epoch in range(config.refinement.warm_restart_epochs):
            epoch_losses = []
            for batch_x, batch_y in data.train_loader:
                optimizer.zero_grad()
                prediction, _ = model(batch_x)
                if not torch.isfinite(prediction).all():
                    return {"enabled": True, "completed": False, "failure": "nonfinite_prediction"}
                loss = criterion(prediction, batch_y)
                if not torch.isfinite(loss):
                    return {"enabled": True, "completed": False, "failure": "nonfinite_loss"}
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu()))
            losses.append(float(np.mean(epoch_losses)))

    if config.refinement.lbfgs_enabled:
        model.train()
        optimizer = torch.optim.LBFGS(model.parameters(), max_iter=config.refinement.lbfgs_max_iter, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            prediction, _ = model(train_x)
            loss = criterion(prediction, train_y)
            loss.backward()
            return loss

        final_loss = optimizer.step(closure)
        losses.append(float(final_loss.detach().cpu()))
    elif config.refinement.epochs > 0:
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=config.refinement.lr)
        for _ in range(config.refinement.epochs):
            epoch_losses = []
            for batch_x, batch_y in data.train_loader:
                optimizer.zero_grad()
                prediction, _ = model(batch_x)
                if not torch.isfinite(prediction).all():
                    return {"enabled": True, "completed": False, "failure": "nonfinite_prediction"}
                loss = criterion(prediction, batch_y)
                if not torch.isfinite(loss):
                    return {"enabled": True, "completed": False, "failure": "nonfinite_loss"}
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu()))
            losses.append(float(np.mean(epoch_losses)))

    return {
        "enabled": True,
        "completed": True,
        "epochs": config.refinement.epochs,
        "warm_restart_epochs": config.refinement.warm_restart_epochs,
        "lbfgs_enabled": config.refinement.lbfgs_enabled,
        "lbfgs_max_iter": config.refinement.lbfgs_max_iter,
        "final_clip": config.refinement.final_clip,
        "loss_history": losses,
        "formula": model.export_formula(),
    }


def _run_search_experiment(
    config: Config,
    config_path: Path,
    project_root: Path,
    run_dir: Path,
    data: DataBundle,
) -> dict[str, Any]:
    search_dir = run_dir / "artifacts" / "search_candidates"
    search_dir.mkdir(parents=True, exist_ok=True)
    templates = config.search.templates or [config.model.template_id]
    operators = config.search.operators or [config.model.variant]
    multistart_k = max(config.search.multistart_k, 1)
    beam_top_k = max(config.search.beam_top_k, 1)
    candidates: list[dict[str, Any]] = []

    for operator in operators:
        for template_id in templates:
            for index in range(multistart_k):
                candidate_seed = config.seed + index
                candidate_config = deepcopy(config)
                candidate_config.model.variant = operator
                candidate_config.model.template_id = template_id
                candidate_config.search.enabled = False
                candidate_config.refinement.enabled = False
                candidate_config.refinement.affine_calibration = False
                set_seed(candidate_seed)
                candidate_name = f"{operator}-{template_id}-seed{candidate_seed}"
                candidate_dir = search_dir / candidate_name
                candidate_dir.mkdir(parents=True, exist_ok=True)
                (candidate_dir / "artifacts").mkdir(exist_ok=True)
                state = _run_torch_experiment(candidate_config, config_path, project_root, candidate_dir, data)
                candidates.append(
                    {
                        "candidate_name": candidate_name,
                        "operator_variant": operator,
                        "template_id": template_id,
                        "candidate_seed": candidate_seed,
                        "status": state["status"],
                        "selection_metric": state["best_val"] if state["best_val"] is not None else math.inf,
                        "pre_refine_test_loss": state["test_loss"],
                        "formula": state["formula"],
                    }
                )

    successful_candidates = [candidate for candidate in candidates if candidate["status"] == "success"]
    selected = sorted(successful_candidates, key=lambda item: item["selection_metric"])[:beam_top_k]
    refined_candidates: list[dict[str, Any]] = []

    for rank, candidate in enumerate(selected, start=1):
        refined_config = deepcopy(config)
        refined_config.model.variant = candidate["operator_variant"]
        refined_config.model.template_id = candidate["template_id"]
        refined_config.search.enabled = False
        candidate_seed = candidate["candidate_seed"]
        set_seed(candidate_seed)
        refined_dir = search_dir / f"rank{rank}-{candidate['candidate_name']}-refined"
        refined_dir.mkdir(parents=True, exist_ok=True)
        (refined_dir / "artifacts").mkdir(exist_ok=True)
        state = _run_torch_experiment(refined_config, config_path, project_root, refined_dir, data)
        refined_candidates.append(
            {
                **candidate,
                "search_rank": rank,
                "status": state["status"],
                "post_refine_val_loss": state.get("post_refine_val_loss"),
                "post_refine_test_loss": state["test_loss"],
                "formula": state["formula"],
                "refinement": state["refinement"],
                "affine": state.get("affine"),
                "prediction_array": state["prediction_array"],
                "checkpoint_path": state["checkpoint_path"],
            }
        )

    if not refined_candidates:
        return {
            "status": "failed_exception",
            "failure_type": "search_no_successful_candidates",
            "best_epoch": -1,
            "best_val": None,
            "post_refine_val_loss": None,
            "test_loss": None,
            "train_losses": [],
            "val_losses": [],
            "val_stats": {},
            "test_stats": {},
            "clip_history": [],
            "first_nonfinite_epoch": None,
            "last_grad_norm": 0.0,
            "gradient_norm_peak": None,
            "x_branch_peak_abs": None,
            "y_branch_peak_abs": None,
            "representation_peak_abs": None,
            "clip_hit_rate": None,
            "output_nonfinite_count": 0.0,
            "formula": "search failed: no successful candidates",
            "refinement": {"enabled": False},
            "affine": {"enabled": False},
            "checkpoint_payload": {"candidates": candidates},
            "prediction_array": None,
            "checkpoint_path": None,
            "search": {
                "enabled": True,
                "candidates": candidates,
                "selected_candidates": [],
                "best_candidate": None,
            },
        }

    best_refined = min(
        refined_candidates,
        key=lambda item: item["post_refine_val_loss"] if item["post_refine_val_loss"] is not None else math.inf,
    )
    serialized_selected = [
        {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in candidate.items()
            if key != "prediction_array"
        }
        for candidate in refined_candidates
    ]
    best_serialized = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in best_refined.items()
        if key != "prediction_array"
    }
    return {
        "status": "success",
        "failure_type": None,
        "best_epoch": None,
        "best_val": best_refined["selection_metric"],
        "post_refine_val_loss": best_refined["post_refine_val_loss"],
        "test_loss": best_refined["post_refine_test_loss"],
        "train_losses": [],
        "val_losses": [],
        "val_stats": {},
        "test_stats": {},
        "clip_history": [],
        "first_nonfinite_epoch": None,
        "last_grad_norm": 0.0,
        "gradient_norm_peak": None,
        "x_branch_peak_abs": None,
        "y_branch_peak_abs": None,
        "representation_peak_abs": None,
        "clip_hit_rate": None,
        "output_nonfinite_count": 0.0,
        "formula": best_refined["formula"],
        "refinement": best_refined["refinement"],
        "affine": best_refined.get("affine", {"enabled": False}),
        "checkpoint_payload": {"candidates": candidates, "selected_candidates": refined_candidates},
        "prediction_array": best_refined["prediction_array"],
        "checkpoint_path": best_refined["checkpoint_path"],
        "search": {
            "enabled": True,
            "candidates": candidates,
            "selected_candidates": serialized_selected,
            "best_candidate": best_serialized,
        },
    }


def _run_torch_experiment(
    config: Config,
    config_path: Path,
    project_root: Path,
    run_dir: Path,
    data: DataBundle,
) -> dict[str, Any]:
    console = Console()
    model = build_torch_model(config.model)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = math.inf
    best_epoch = -1
    best_state = None
    failure_type: str | None = None
    status = "success"
    last_grad_norm = 0.0
    gradient_norm_peak = 0.0
    val_stats: dict[str, float] = {}
    test_stats: dict[str, float] = {}
    clip_history: list[float] = []
    first_nonfinite_epoch: int | None = None
    x_branch_peak_abs: float | None = None
    y_branch_peak_abs: float | None = None
    representation_peak_abs: float | None = None
    clip_hit_rates: list[float] = []
    output_nonfinite_count = 0.0
    affine_summary: dict[str, Any] = {"enabled": False}
    post_refine_val_loss: float | None = None
    pre_refine_test_loss: float | None = None

    progress = Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("epoch {task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    )

    with progress:
        task_id = progress.add_task("Training", total=config.train.epochs)
        for epoch in range(config.train.epochs):
            model.set_epoch(epoch, config.train.epochs)
            clip_history.append(model.current_clip_value if model.current_clip_value is not None else float("nan"))
            model.train()
            batch_losses = []
            epoch_failed = False
            for batch_x, batch_y in data.train_loader:
                optimizer.zero_grad()
                prediction, batch_stats = model(batch_x)
                if batch_stats.get("x_branch_peak_abs") is not None:
                    x_branch_peak_abs = max(x_branch_peak_abs or 0.0, batch_stats["x_branch_peak_abs"])
                if batch_stats.get("y_branch_peak_abs") is not None:
                    y_branch_peak_abs = max(y_branch_peak_abs or 0.0, batch_stats["y_branch_peak_abs"])
                if batch_stats.get("representation_peak_abs") is not None:
                    representation_peak_abs = max(representation_peak_abs or 0.0, batch_stats["representation_peak_abs"])
                if not math.isnan(batch_stats.get("clip_hit_rate", float("nan"))):
                    clip_hit_rates.append(batch_stats["clip_hit_rate"])
                output_nonfinite_count += batch_stats.get("output_nonfinite_count", 0.0)
                if not torch.isfinite(prediction).all():
                    failure_type = "failed_nonfinite"
                    status = "failed_nonfinite"
                    first_nonfinite_epoch = epoch + 1
                    epoch_failed = True
                    break
                loss = criterion(prediction, batch_y)
                if not torch.isfinite(loss):
                    failure_type = "failed_nan"
                    status = "failed_nan"
                    first_nonfinite_epoch = epoch + 1
                    epoch_failed = True
                    break
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
                if not torch.isfinite(grad_norm):
                    failure_type = "failed_nonfinite"
                    status = "failed_nonfinite"
                    first_nonfinite_epoch = epoch + 1
                    epoch_failed = True
                    break
                last_grad_norm = float(grad_norm)
                gradient_norm_peak = max(gradient_norm_peak, last_grad_norm)
                optimizer.step()
                batch_losses.append(float(loss.detach().cpu()))

            if epoch_failed:
                break

            train_loss = float(np.mean(batch_losses)) if batch_losses else None
            val_loss, val_stats, _ = _evaluate_torch_model(model, data.val_loader, criterion)
            if train_loss is None or val_loss is None:
                failure_type = "failed_nonfinite"
                status = "failed_nonfinite"
                first_nonfinite_epoch = epoch + 1
                break
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch + 1
                best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

            progress.update(
                task_id,
                advance=1,
                description=f"{model_label_from_config(config.model)} loss={train_loss:.4f} val={val_loss:.4f} best={best_val:.4f}",
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    pre_refine_test_loss, _, _ = _evaluate_torch_model(model, data.test_loader, criterion)
    refinement_summary = _run_refinement(model, data, config, criterion)
    affine_tuple: tuple[float, float] | None = None
    if config.refinement.affine_calibration:
        calibration_x, calibration_y = _split_tensors(data, config.refinement.calibration_split)
        affine_summary = _solve_affine_calibration(model, calibration_x, calibration_y, config.train.batch_size)
        if affine_summary.get("completed"):
            affine_tuple = (affine_summary["a"], affine_summary["b"])

    post_refine_val_loss, _, _ = _evaluate_torch_model(model, data.val_loader, criterion, affine=affine_tuple)
    test_loss, test_stats, test_predictions = _evaluate_torch_model(model, data.test_loader, criterion, affine=affine_tuple)
    _, _, full_predictions = _evaluate_torch_model(
        model,
        torch.utils.data.DataLoader(torch.utils.data.TensorDataset(data.full_x, data.full_y), batch_size=config.train.batch_size, shuffle=False),
        criterion,
        affine=affine_tuple,
    )
    if test_loss is None and status == "success":
        status = "failed_nonfinite"
        failure_type = "failed_nonfinite"

    checkpoint_path = run_dir / "artifacts" / "best.pt"
    formula = model.export_formula()
    if affine_summary.get("completed"):
        formula = f"{affine_summary['a']:.6f} * ({formula}) + {affine_summary['b']:.6f}"
    torch.save(model.state_dict(), checkpoint_path)

    if refinement_summary.get("enabled") and refinement_summary.get("formula"):
        (run_dir / "artifacts" / "refinement_formula.txt").write_text(refinement_summary["formula"] + "\n", encoding="utf-8")

    return {
        "status": status,
        "failure_type": failure_type,
        "best_epoch": best_epoch,
        "best_val": best_val if best_val < math.inf else None,
        "test_loss": test_loss,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_stats": val_stats,
        "test_stats": test_stats,
        "clip_history": clip_history,
        "first_nonfinite_epoch": first_nonfinite_epoch,
        "last_grad_norm": last_grad_norm,
        "gradient_norm_peak": gradient_norm_peak,
        "x_branch_peak_abs": x_branch_peak_abs,
        "y_branch_peak_abs": y_branch_peak_abs,
        "representation_peak_abs": representation_peak_abs,
        "clip_hit_rate": float(np.mean(clip_hit_rates)) if clip_hit_rates else None,
        "output_nonfinite_count": output_nonfinite_count,
        "formula": formula,
        "refinement": refinement_summary,
        "affine": affine_summary,
        "post_refine_val_loss": post_refine_val_loss,
        "pre_refine_test_loss": pre_refine_test_loss,
        "checkpoint_payload": None,
        "prediction_array": full_predictions,
        "checkpoint_path": checkpoint_path,
    }


def _run_external_experiment(
    config: Config,
    run_dir: Path,
    data: DataBundle,
) -> dict[str, Any]:
    family = config.model.family.lower()
    try:
        if family == "kan":
            result = train_kan_baseline(data, config)
        elif family == "pysr":
            result = train_pysr_baseline(data, config)
        else:
            raise ValueError(f"Unsupported external family: {family}")
    except Exception as exc:
        return {
            "status": "failed_exception",
            "failure_type": "failed_exception",
            "best_epoch": -1,
            "best_val": None,
            "test_loss": None,
            "train_losses": [],
            "val_losses": [],
            "val_stats": {},
            "test_stats": {},
            "clip_history": [],
            "first_nonfinite_epoch": None,
            "last_grad_norm": 0.0,
            "gradient_norm_peak": None,
            "x_branch_peak_abs": None,
            "y_branch_peak_abs": None,
            "representation_peak_abs": None,
            "clip_hit_rate": None,
            "output_nonfinite_count": 0.0,
            "formula": f"{family} failed: {exc}",
            "refinement": {"enabled": False},
            "affine": {"enabled": False},
            "post_refine_val_loss": None,
            "checkpoint_payload": {"exception": str(exc)},
            "prediction_array": None,
            "checkpoint_path": None,
            "exception_message": str(exc),
        }

    checkpoint_path = run_dir / "artifacts" / f"{family}_state.json"
    checkpoint_path.write_text(json.dumps(result.checkpoint_payload, indent=2, default=str), encoding="utf-8")
    return {
        "status": result.status,
        "failure_type": result.failure_type,
        "best_epoch": result.best_epoch,
        "best_val": result.val_loss,
        "test_loss": result.test_loss,
        "train_losses": [],
        "val_losses": [],
        "val_stats": {},
        "test_stats": result.stats,
        "clip_history": [],
        "first_nonfinite_epoch": None,
        "last_grad_norm": 0.0,
        "gradient_norm_peak": None,
        "x_branch_peak_abs": None,
        "y_branch_peak_abs": None,
        "representation_peak_abs": None,
        "clip_hit_rate": None,
        "output_nonfinite_count": result.stats.get("output_nonfinite_count", 0.0),
        "formula": result.formula,
        "refinement": {"enabled": False},
        "affine": {"enabled": False},
        "post_refine_val_loss": None,
        "pre_refine_test_loss": None,
        "checkpoint_payload": result.checkpoint_payload,
        "prediction_array": result.predictions["full"],
        "checkpoint_path": checkpoint_path,
    }


def _recipe_model_label(config: Config, descriptor: dict[str, Any]) -> str:
    if config.search.enabled:
        return "eml_headpp"
    if (
        descriptor["model_family"] == "eml"
        and config.refinement.enabled
        and config.refinement.affine_calibration
        and config.model.variant == "posonly"
    ):
        mapping = {
            "eml2_sum_quad": "eml_headpp_quad",
            "eml2_sum_affine": "eml_headpp_affine",
        }
        return mapping.get(config.model.template_id, f"eml_headpp_{config.model.template_id}")
    return descriptor["model_label"]


def run_experiment(config: Config, config_path: Path, project_root: Path) -> RunResult:
    console = Console()
    runs_dir = project_root / "runs"
    notes_dir = project_root / "notes"
    runs_dir.mkdir(exist_ok=True)
    notes_dir.mkdir(exist_ok=True)

    set_seed(config.seed)
    data = build_dataloaders(config.data, config.train, config.seed)
    experiment_name = f"{config.experiment.name}-seed{config.seed}" if f"seed{config.seed}" not in config.experiment.name else config.experiment.name
    run_dir = build_run_dir(runs_dir, experiment_name)
    started_at = time.perf_counter()

    if config.model.family.lower() == "eml" and config.search.enabled:
        run_state = _run_search_experiment(config, config_path, project_root, run_dir, data)
    elif config.model.family.lower() in {"eml", "mlp"}:
        run_state = _run_torch_experiment(config, config_path, project_root, run_dir, data)
    else:
        run_state = _run_external_experiment(config, run_dir, data)

    runtime_seconds = time.perf_counter() - started_at
    formula_path = run_dir / "artifacts" / "formula.txt"
    formula_path.write_text(run_state["formula"] + "\n", encoding="utf-8")
    save_prediction_plot_from_arrays(
        data.full_x.detach().cpu().numpy(),
        data.full_y.detach().cpu().numpy(),
        run_state["prediction_array"],
        run_dir / "artifacts" / "prediction.png",
    )
    save_loss_plot(run_state["train_losses"], run_state["val_losses"], run_dir / "artifacts" / "loss.png")

    (run_dir / "config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")

    if "schedule_scan" in config.experiment.tags:
        sweep_block = "schedule_scan"
    elif "clip_scan" in config.experiment.tags:
        sweep_block = "clip_scan"
    elif "stress_benchmark" in config.experiment.tags:
        sweep_block = "stress_benchmark"
    else:
        sweep_block = "benchmark"

    descriptor = model_descriptor_from_config(config.model)
    if config.search.enabled:
        descriptor["model_label"] = "eml_headpp"
        descriptor["template_id"] = run_state.get("search", {}).get("best_candidate", {}).get("template_id")
        descriptor["selected_operator_variant"] = run_state.get("search", {}).get("best_candidate", {}).get("operator_variant")
    else:
        descriptor["model_label"] = _recipe_model_label(config, descriptor)
        if descriptor["model_label"].startswith("eml_headpp"):
            descriptor["selected_operator_variant"] = config.model.variant
    metrics: dict[str, Any] = {
        "created_at": utc_timestamp(),
        "experiment_name": config.experiment.name,
        "run_name": run_dir.name,
        "seed": config.seed,
        "variant": config.model.variant,
        "model_family": descriptor["model_family"],
        "model_label": descriptor["model_label"],
        "objective_name": config.data.function_name,
        "difficulty_level": data.difficulty_level,
        "diagnostic_axis": data.diagnostic_axis,
        "overflow_failure_mode": data.overflow_failure_mode,
        "stress_exp_coeff": data.stress_exp_coeff,
        "data_x_range": data.x_range,
        "run_group": config.experiment.group_name,
        "sweep_block": sweep_block,
        "tags": config.experiment.tags,
        "completed": run_state["status"] == "success",
        "status": run_state["status"],
        "failure_type": run_state["failure_type"],
        "encountered_nan": run_state["failure_type"] == "failed_nan",
        "best_epoch": run_state["best_epoch"],
        "train_loss_final": run_state["train_losses"][-1] if run_state["train_losses"] else None,
        "val_loss_best": run_state["best_val"],
        "post_refine_val_loss": run_state.get("post_refine_val_loss"),
        "pre_refine_test_loss": run_state.get("pre_refine_test_loss"),
        "test_loss": run_state["test_loss"],
        "last_grad_norm": run_state["last_grad_norm"],
        "gradient_norm_peak": run_state["gradient_norm_peak"],
        "first_nonfinite_epoch": run_state["first_nonfinite_epoch"],
        "x_branch_peak_abs": run_state["x_branch_peak_abs"],
        "y_branch_peak_abs": run_state["y_branch_peak_abs"],
        "representation_peak_abs": run_state["representation_peak_abs"],
        "clip_hit_rate": run_state["clip_hit_rate"],
        "output_nonfinite_count": run_state["output_nonfinite_count"],
        "configured_clip_value": config.model.clip_value,
        "anneal_start_clip": config.model.anneal.start_clip,
        "anneal_end_clip": config.model.anneal.end_clip,
        "anneal_schedule": config.model.anneal.schedule,
        "init_gain": config.model.init_gain,
        "runtime_seconds": runtime_seconds,
        "formula": run_state["formula"],
        "template_id": descriptor.get("template_id", config.model.template_id),
        "selected_operator_variant": descriptor.get("selected_operator_variant"),
        "exception_message": run_state.get("exception_message"),
        "dependency_status": {
            "kan": dependency_available("kan"),
            "pysr": dependency_available("pysr"),
        },
        "baseline_descriptor": descriptor,
        "val_stats": run_state["val_stats"],
        "test_stats": run_state["test_stats"],
        "train_loss_history": run_state["train_losses"],
        "val_loss_history": run_state["val_losses"],
        "clip_schedule_summary": {
            "variant": config.model.variant,
            "history": run_state["clip_history"],
            "start": run_state["clip_history"][0] if run_state["clip_history"] else None,
            "end": run_state["clip_history"][-1] if run_state["clip_history"] else None,
        },
        "refinement": run_state["refinement"],
        "affine": run_state.get("affine", {"enabled": False}),
        "search": run_state.get("search", {"enabled": False}),
        "config": config.to_dict(),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    note = build_note_markdown(
        run_name=run_dir.name,
        created_at=metrics["created_at"],
        status=run_state["status"],
        objective=f"Fit {config.data.function_name} with the {descriptor['model_label']} model under {descriptor['model_family']} family.",
        hypothesis="Cross-family comparison should separate operator-stability effects from generic function-fitting baselines.",
        config_summary=[
            f"config={config_path.name}",
            f"model_family={descriptor['model_family']}",
            f"model_label={descriptor['model_label']}",
            f"variant={config.model.variant}",
            f"template_id={metrics['template_id']}",
            f"function={config.data.function_name}",
            f"seed={config.seed}",
            f"x_range={config.data.x_range}",
            f"init_gain={config.model.init_gain}",
            f"clip_value={config.model.clip_value}",
            f"epochs={config.train.epochs}",
            f"batch_size={config.train.batch_size}",
            f"lr={config.train.lr}",
        ],
        results=[
            f"status={run_state['status']}",
            f"best_epoch={run_state['best_epoch']}",
            f"best_val_loss={metrics['val_loss_best']}",
            f"pre_refine_test_loss={metrics['pre_refine_test_loss']}",
            f"post_refine_val_loss={metrics['post_refine_val_loss']}",
            f"test_loss={metrics['test_loss']}",
            f"runtime_seconds={metrics['runtime_seconds']:.3f}",
            f"failure_type={run_state['failure_type']}",
            f"diagnostic_axis={data.diagnostic_axis}",
            f"stress_exp_coeff={data.stress_exp_coeff}",
            f"sweep_block={metrics['sweep_block']}",
        ],
        observations=[
            f"gradient peak={run_state['gradient_norm_peak']}",
            f"x branch peak abs={run_state['x_branch_peak_abs']}",
            f"representation peak abs={run_state['representation_peak_abs']}",
            f"clip hit rate={metrics['clip_hit_rate']}",
            f"selected_operator_variant={metrics['selected_operator_variant']}",
            f"output finite ratio={run_state['test_stats'].get('output_finite_ratio')}",
            f"dependency status={metrics['dependency_status']}",
        ],
        next_step="Aggregate the group summary and inspect cross-family stability and stress-boundary behavior.",
    )
    (run_dir / "note.md").write_text(note, encoding="utf-8")
    sync_cards_from_runs(notes_dir, runs_dir)
    write_notes_index(notes_dir, runs_dir)

    table = Table(title="Experiment Summary")
    table.add_column("Run")
    table.add_column("Family")
    table.add_column("Label")
    table.add_column("Status")
    table.add_column("Best Val")
    table.add_column("Test Loss")
    table.add_row(
        run_dir.name,
        descriptor["model_family"],
        descriptor["model_label"],
        run_state["status"],
        f"{metrics['val_loss_best']:.6f}" if metrics["val_loss_best"] is not None else "-",
        f"{metrics['test_loss']:.6f}" if metrics["test_loss"] is not None else "-",
    )
    console.print(table)
    return RunResult(run_dir=run_dir, metrics=metrics)


def run_sweep(config: Config, config_path: Path, project_root: Path) -> list[RunResult]:
    sweep_cfg = config.experiment.sweep
    seeds = sweep_cfg.seeds or [config.seed]
    families = sweep_cfg.model_families or [config.model.family]
    variants = sweep_cfg.variants or [config.model.variant]
    functions = sweep_cfg.functions or [config.data.function_name]
    stress_functions = sweep_cfg.stress_functions or [config.data.function_name]
    templates = sweep_cfg.templates or [config.model.template_id]
    clip_values = sweep_cfg.clip_values
    clip_scan_functions = sweep_cfg.clip_scan_functions
    clip_scan_variants = sweep_cfg.clip_scan_variants
    anneal_schedules = sweep_cfg.anneal_schedules
    stress_exp_coeffs = sweep_cfg.stress_exp_coeffs
    stress_x_ranges = sweep_cfg.stress_x_ranges
    stress_init_gains = sweep_cfg.stress_init_gains

    clip_scan_enabled = bool(clip_values and clip_scan_functions and clip_scan_variants)
    schedule_scan_enabled = bool(anneal_schedules)
    stress_enabled = bool(stress_exp_coeffs and stress_x_ranges)
    benchmark_enabled = bool(sweep_cfg.functions)
    if not benchmark_enabled and not (clip_scan_enabled or schedule_scan_enabled or stress_enabled):
        benchmark_enabled = True
    run_results: list[RunResult] = []

    if benchmark_enabled:
        for family in families:
            family_variants = variants if family == "eml" else [config.model.variant]
            family_templates = templates if family == "eml" else [config.model.template_id]
            for function_name in functions:
                for template_id in family_templates:
                    for variant in family_variants:
                        for seed in seeds:
                            run_config = config.clone_with_overrides(
                                seed=seed,
                                family=family,
                                variant=variant,
                                template_id=template_id,
                                function_name=function_name,
                            )
                            run_config.experiment.group_name = config.experiment.group_name or config.experiment.name
                            run_results.append(run_experiment(run_config, config_path, project_root))

    if clip_values and clip_scan_functions and clip_scan_variants:
        for function_name in clip_scan_functions:
            for variant in clip_scan_variants:
                for clip_value in clip_values:
                    for seed in seeds:
                        run_config = config.clone_with_overrides(
                            seed=seed,
                            family="eml",
                            variant=variant,
                            function_name=function_name,
                            clip_value=clip_value,
                            sweep_block="clip_scan",
                        )
                        run_config.experiment.group_name = config.experiment.group_name or config.experiment.name
                        run_results.append(run_experiment(run_config, config_path, project_root))

    if anneal_schedules:
        schedule_functions = sweep_cfg.schedule_functions or [config.data.function_name]
        for function_name in schedule_functions:
            for schedule_name in anneal_schedules:
                for seed in seeds:
                    run_config = config.clone_with_overrides(
                        seed=seed,
                        family="eml",
                        variant="anneal",
                        function_name=function_name,
                        sweep_block="schedule_scan",
                        anneal_schedule=schedule_name,
                    )
                    run_config.experiment.group_name = config.experiment.group_name or config.experiment.name
                    run_results.append(run_experiment(run_config, config_path, project_root))

    if stress_exp_coeffs and stress_x_ranges:
        init_gains = stress_init_gains or [config.model.init_gain]
        for family in families:
            family_variants = variants if family == "eml" else [config.model.variant]
            family_templates = templates if family == "eml" else [config.model.template_id]
            for base_function_name in stress_functions:
                for stress_exp_coeff in stress_exp_coeffs:
                    stress_function_name = make_stress_function_name(stress_exp_coeff, base_function_name)
                    for x_range in stress_x_ranges:
                        for init_gain in init_gains:
                            for template_id in family_templates:
                                for variant in family_variants:
                                    for seed in seeds:
                                        run_config = config.clone_with_overrides(
                                            seed=seed,
                                            family=family,
                                            variant=variant,
                                            template_id=template_id,
                                            function_name=stress_function_name,
                                            x_range=x_range,
                                            init_gain=init_gain,
                                            sweep_block="stress_benchmark",
                                        )
                                        run_config.experiment.group_name = config.experiment.group_name or config.experiment.name
                                        run_config.experiment.tags = [*run_config.experiment.tags, "stress_benchmark"]
                                        run_results.append(run_experiment(run_config, config_path, project_root))
    return run_results


def aggregate_group(group_name: str, project_root: Path) -> Path:
    runs_dir = project_root / "runs"
    notes_dir = project_root / "notes"
    groups_dir = runs_dir / "groups" / group_name
    groups_dir.mkdir(parents=True, exist_ok=True)

    rows_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for metrics_path in runs_dir.glob("*/metrics.json"):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics.get("run_group") != group_name:
            continue
        row = {
            "created_at": metrics.get("created_at"),
            "run_name": metrics["run_name"],
            "model_family": metrics.get("model_family", "eml"),
            "model_label": metrics.get("model_label", metrics.get("variant")),
            "variant": metrics.get("variant"),
            "seed": metrics["seed"],
            "objective_name": metrics["objective_name"],
            "difficulty_level": metrics.get("difficulty_level"),
            "diagnostic_axis": metrics.get("diagnostic_axis"),
            "overflow_failure_mode": metrics.get("overflow_failure_mode"),
            "stress_exp_coeff": metrics.get("stress_exp_coeff"),
            "data_x_range": metrics.get("data_x_range"),
            "init_gain": metrics.get("init_gain"),
            "sweep_block": metrics.get("sweep_block", "benchmark"),
            "status": metrics["status"],
            "failure_type": metrics.get("failure_type"),
            "best_epoch": metrics.get("best_epoch"),
            "val_loss_best": metrics.get("val_loss_best"),
            "post_refine_val_loss": metrics.get("post_refine_val_loss"),
            "pre_refine_test_loss": metrics.get("pre_refine_test_loss"),
            "test_loss": metrics.get("test_loss"),
            "runtime_seconds": metrics.get("runtime_seconds"),
            "first_nonfinite_epoch": metrics.get("first_nonfinite_epoch"),
            "x_branch_peak_abs": metrics.get("x_branch_peak_abs"),
            "representation_peak_abs": metrics.get("representation_peak_abs"),
            "gradient_norm_peak": metrics.get("gradient_norm_peak"),
            "clip_hit_rate": metrics.get("clip_hit_rate"),
            "configured_clip_value": metrics.get("configured_clip_value"),
            "anneal_schedule": metrics.get("anneal_schedule"),
            "template_id": metrics.get("template_id"),
            "selected_operator_variant": metrics.get("selected_operator_variant"),
        }
        dedupe_key = (
            row["model_family"],
            row["model_label"],
            row["variant"],
            row["seed"],
            row["objective_name"],
            tuple(row["data_x_range"]) if row["data_x_range"] is not None else None,
            row["stress_exp_coeff"],
            row["init_gain"],
            row["sweep_block"],
        )
        existing = rows_by_key.get(dedupe_key)
        if existing is None or row["run_name"] > existing["run_name"]:
            rows_by_key[dedupe_key] = row

    rows = list(rows_by_key.values())

    if not rows:
        raise ValueError(f"No runs found for group: {group_name}")

    summary_csv_path = groups_dir / "summary.csv"
    with summary_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    benchmark_rows = [row for row in rows if row["sweep_block"] == "benchmark"] or rows

    model_summary = []
    for model_label in sorted({row["model_label"] for row in benchmark_rows}):
        subset = [row for row in benchmark_rows if row["model_label"] == model_label]
        successes = [row for row in subset if row["status"] == "success"]
        finite_metric_successes = [row for row in successes if _has_finite_core_metrics(row)]
        nonfinite_metric_count = len(successes) - len(finite_metric_successes)
        model_summary.append(
            {
                "model_family": subset[0]["model_family"],
                "model_label": model_label,
                "runs": len(subset),
                "success_count": len(successes),
                "finite_metric_success_count": len(finite_metric_successes),
                "nonfinite_metric_count": nonfinite_metric_count,
                "success_rate": len(successes) / len(subset),
                "nan_failure_rate": sum(1 for row in subset if row["status"] == "failed_nan") / len(subset),
                "mean_best_val_loss": _safe_mean([row["val_loss_best"] for row in finite_metric_successes]),
                "std_best_val_loss": _safe_std([row["val_loss_best"] for row in finite_metric_successes]),
                "mean_test_loss": _safe_mean([row["test_loss"] for row in finite_metric_successes]),
                "std_test_loss": _safe_std([row["test_loss"] for row in finite_metric_successes]),
                "mean_runtime_seconds": _safe_mean([row["runtime_seconds"] for row in subset]),
            }
        )

    function_summary = []
    for function_name in sorted({row["objective_name"] for row in benchmark_rows}):
        for model_label in sorted({row["model_label"] for row in benchmark_rows}):
            subset = [row for row in benchmark_rows if row["objective_name"] == function_name and row["model_label"] == model_label]
            if not subset:
                continue
            successes = [row for row in subset if row["status"] == "success"]
            finite_metric_successes = [row for row in successes if _has_finite_core_metrics(row)]
            function_summary.append(
                {
                    "objective_name": function_name,
                    "model_label": model_label,
                    "model_family": subset[0]["model_family"],
                    "difficulty_level": subset[0]["difficulty_level"],
                    "diagnostic_axis": subset[0]["diagnostic_axis"],
                    "success_rate": len(successes) / len(subset),
                    "finite_metric_success_count": len(finite_metric_successes),
                    "nonfinite_metric_count": len(successes) - len(finite_metric_successes),
                    "mean_best_val_loss": _safe_mean([row["val_loss_best"] for row in finite_metric_successes]),
                    "std_best_val_loss": _safe_std([row["val_loss_best"] for row in finite_metric_successes]),
                    "mean_test_loss": _safe_mean([row["test_loss"] for row in finite_metric_successes]),
                    "std_test_loss": _safe_std([row["test_loss"] for row in finite_metric_successes]),
                    "mean_runtime_seconds": _safe_mean([row["runtime_seconds"] for row in subset]),
                    "median_first_nonfinite_epoch": (
                        float(np.median([row["first_nonfinite_epoch"] for row in subset if row["first_nonfinite_epoch"] is not None]))
                        if any(row["first_nonfinite_epoch"] is not None for row in subset)
                        else None
                    ),
                    "mean_x_branch_peak_abs": _safe_mean([row["x_branch_peak_abs"] for row in subset]),
                    "mean_representation_peak_abs": _safe_mean([row["representation_peak_abs"] for row in subset]),
                    "mean_gradient_norm_peak": _safe_mean([row["gradient_norm_peak"] for row in subset]),
                    "mean_clip_hit_rate": _safe_mean([row["clip_hit_rate"] for row in subset]),
                }
            )

    axis_summary = []
    for axis_name in sorted({row["diagnostic_axis"] for row in benchmark_rows if row["diagnostic_axis"]}):
        for model_label in sorted({row["model_label"] for row in benchmark_rows}):
            subset = [row for row in benchmark_rows if row["diagnostic_axis"] == axis_name and row["model_label"] == model_label]
            if not subset:
                continue
            successes = [row for row in subset if row["status"] == "success"]
            finite_metric_successes = [row for row in successes if _has_finite_core_metrics(row)]
            axis_summary.append(
                {
                    "diagnostic_axis": axis_name,
                    "model_label": model_label,
                    "success_rate": len(successes) / len(subset),
                    "finite_metric_success_count": len(finite_metric_successes),
                    "nonfinite_metric_count": len(successes) - len(finite_metric_successes),
                    "mean_test_loss": _safe_mean([row["test_loss"] for row in finite_metric_successes]),
                    "std_test_loss": _safe_std([row["test_loss"] for row in finite_metric_successes]),
                    "mean_gradient_norm_peak": _safe_mean([row["gradient_norm_peak"] for row in subset]),
                    "mean_clip_hit_rate": _safe_mean([row["clip_hit_rate"] for row in subset]),
                }
            )

    failure_mode_summary = []
    for mode_name in sorted({row["overflow_failure_mode"] for row in rows if row["overflow_failure_mode"]}):
        for model_label in sorted({row["model_label"] for row in rows}):
            subset = [row for row in rows if row["overflow_failure_mode"] == mode_name and row["model_label"] == model_label and row["sweep_block"] == "benchmark"]
            if not subset:
                continue
            successes = [row for row in subset if row["status"] == "success"]
            finite_metric_successes = [row for row in successes if _has_finite_core_metrics(row)]
            failure_mode_summary.append(
                {
                    "overflow_failure_mode": mode_name,
                    "model_label": model_label,
                    "success_rate": len(successes) / len(subset),
                    "finite_metric_success_count": len(finite_metric_successes),
                    "nonfinite_metric_count": len(successes) - len(finite_metric_successes),
                    "mean_test_loss": _safe_mean([row["test_loss"] for row in finite_metric_successes]),
                    "mean_gradient_norm_peak": _safe_mean([row["gradient_norm_peak"] for row in subset]),
                    "mean_clip_hit_rate": _safe_mean([row["clip_hit_rate"] for row in subset]),
                }
            )

    clip_scan_summary = []
    clip_scan_rows = [row for row in rows if row["sweep_block"] == "clip_scan"]
    for function_name in sorted({row["objective_name"] for row in clip_scan_rows}):
        for model_label in sorted({row["model_label"] for row in clip_scan_rows}):
            for clip_value in sorted({row["configured_clip_value"] for row in clip_scan_rows if row["configured_clip_value"] is not None}):
                subset = [row for row in clip_scan_rows if row["objective_name"] == function_name and row["model_label"] == model_label and row["configured_clip_value"] == clip_value]
                if not subset:
                    continue
                successes = [row for row in subset if row["status"] == "success"]
                finite_metric_successes = [row for row in successes if _has_finite_core_metrics(row)]
                clip_scan_summary.append(
                    {
                        "objective_name": function_name,
                        "model_label": model_label,
                        "configured_clip_value": clip_value,
                        "success_rate": len(successes) / len(subset),
                        "finite_metric_success_count": len(finite_metric_successes),
                        "nonfinite_metric_count": len(successes) - len(finite_metric_successes),
                        "mean_test_loss": _safe_mean([row["test_loss"] for row in finite_metric_successes]),
                        "mean_gradient_norm_peak": _safe_mean([row["gradient_norm_peak"] for row in subset]),
                        "mean_clip_hit_rate": _safe_mean([row["clip_hit_rate"] for row in subset]),
                    }
                )

    schedule_scan_summary = []
    schedule_scan_rows = [row for row in rows if row["sweep_block"] == "schedule_scan"]
    for function_name in sorted({row["objective_name"] for row in schedule_scan_rows}):
        for schedule_name in sorted({row["anneal_schedule"] for row in schedule_scan_rows if row["anneal_schedule"]}):
            subset = [row for row in schedule_scan_rows if row["objective_name"] == function_name and row["anneal_schedule"] == schedule_name]
            successes = [row for row in subset if row["status"] == "success"]
            finite_metric_successes = [row for row in successes if _has_finite_core_metrics(row)]
            schedule_scan_summary.append(
                {
                    "objective_name": function_name,
                    "model_label": schedule_name,
                    "anneal_schedule": schedule_name,
                    "success_rate": len(successes) / len(subset) if subset else 0.0,
                    "finite_metric_success_count": len(finite_metric_successes),
                    "nonfinite_metric_count": len(successes) - len(finite_metric_successes),
                    "mean_test_loss": _safe_mean([row["test_loss"] for row in finite_metric_successes]),
                    "mean_gradient_norm_peak": _safe_mean([row["gradient_norm_peak"] for row in subset]),
                    "mean_clip_hit_rate": _safe_mean([row["clip_hit_rate"] for row in subset]),
                }
            )

    stress_summary = []
    stress_rows = [row for row in rows if row["sweep_block"] == "stress_benchmark"]
    for stress_exp_coeff in sorted({row["stress_exp_coeff"] for row in stress_rows if row["stress_exp_coeff"] is not None}):
        for model_label in sorted({row["model_label"] for row in stress_rows}):
            subset = [row for row in stress_rows if row["stress_exp_coeff"] == stress_exp_coeff and row["model_label"] == model_label]
            if not subset:
                continue
            successes = [row for row in subset if row["status"] == "success"]
            finite_metric_successes = [row for row in successes if _has_finite_core_metrics(row)]
            stress_summary.append(
                {
                    "stress_exp_coeff": stress_exp_coeff,
                    "model_label": model_label,
                    "success_rate": len(successes) / len(subset),
                    "finite_metric_success_count": len(finite_metric_successes),
                    "nonfinite_metric_count": len(successes) - len(finite_metric_successes),
                    "mean_test_loss": _safe_mean([row["test_loss"] for row in finite_metric_successes]),
                    "std_test_loss": _safe_std([row["test_loss"] for row in finite_metric_successes]),
                    "mean_runtime_seconds": _safe_mean([row["runtime_seconds"] for row in subset]),
                    "mean_clip_hit_rate": _safe_mean([row["clip_hit_rate"] for row in subset]),
                }
            )

    payload = {
        "created_at": utc_timestamp(),
        "group_name": group_name,
        "rows": rows,
        "model_summary": model_summary,
        "function_summary": function_summary,
        "axis_summary": axis_summary,
        "failure_mode_summary": failure_mode_summary,
        "clip_scan_summary": clip_scan_summary,
        "schedule_scan_summary": schedule_scan_summary,
        "stress_summary": stress_summary,
    }
    (groups_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    save_success_rate_plot(model_summary, groups_dir / "success_rate.png")
    save_distribution_plot(rows, "val_loss_best", groups_dir / "loss_distribution.png")
    save_failure_breakdown_plot(rows, groups_dir / "failure_breakdown.png")
    save_grouped_bar_plot(function_summary, "objective_name", "success_rate", groups_dir / "success_rate_by_function.png", "Success Rate by Function", "success rate")
    save_grouped_bar_plot(function_summary, "objective_name", "mean_test_loss", groups_dir / "loss_by_function.png", "Mean Test Loss by Function", "test loss")
    save_grouped_bar_plot(function_summary, "objective_name", "mean_runtime_seconds", groups_dir / "runtime_by_function.png", "Mean Runtime by Function", "seconds")
    save_grouped_bar_plot(failure_mode_summary, "overflow_failure_mode", "success_rate", groups_dir / "success_rate_by_mode.png", "Success Rate by Failure Mode", "success rate")
    save_grouped_bar_plot(failure_mode_summary, "overflow_failure_mode", "mean_test_loss", groups_dir / "loss_by_mode.png", "Mean Test Loss by Failure Mode", "test loss")
    save_line_plot(clip_scan_summary, "configured_clip_value", "mean_test_loss", ["objective_name", "model_label"], groups_dir / "loss_vs_clip_c.png", "Mean Test Loss vs Clip C", "test loss")
    save_line_plot(clip_scan_summary, "configured_clip_value", "mean_clip_hit_rate", ["objective_name", "model_label"], groups_dir / "clip_hit_rate_vs_clip_c.png", "Clip Hit Rate vs Clip C", "clip hit rate")
    save_grouped_bar_plot(schedule_scan_summary, "objective_name", "mean_test_loss", groups_dir / "loss_by_schedule.png", "Mean Test Loss by Schedule", "test loss")
    save_line_plot(stress_summary, "stress_exp_coeff", "success_rate", ["model_label"], groups_dir / "stress_success_rate.png", "Stress Success Rate", "success rate")
    save_line_plot(stress_summary, "stress_exp_coeff", "mean_test_loss", ["model_label"], groups_dir / "stress_loss.png", "Stress Mean Test Loss", "test loss")
    save_line_plot(stress_summary, "stress_exp_coeff", "mean_clip_hit_rate", ["model_label"], groups_dir / "stress_clip_hit_rate.png", "Stress Clip Hit Rate", "clip hit rate")

    search_observations = []
    search_rows = [row for row in rows if row.get("model_label") == "eml_headpp"]
    if search_rows:
        recipe_counts: dict[tuple[str | None, str | None], int] = {}
        for row in search_rows:
            key = (row.get("selected_operator_variant"), row.get("template_id"))
            recipe_counts[key] = recipe_counts.get(key, 0) + 1
        for (operator, template_id), count in sorted(recipe_counts.items(), key=lambda item: (-item[1], str(item[0]))):
            search_observations.append(
                f"eml_headpp recipe={operator}/{template_id}: selected {count} runs"
            )
    recipe_rows = [row for row in rows if str(row.get("model_label", "")).startswith("eml_headpp_")]
    recipe_observations = []
    if recipe_rows:
        recipe_counts: dict[tuple[str | None, str | None], int] = {}
        for row in recipe_rows:
            key = (row.get("selected_operator_variant"), row.get("template_id"))
            recipe_counts[key] = recipe_counts.get(key, 0) + 1
        for (operator, template_id), count in sorted(recipe_counts.items(), key=lambda item: (-item[1], str(item[0]))):
            recipe_observations.append(f"eml_headpp main recipe={operator}/{template_id}: selected {count} runs")
    metric_anomaly_observations = [
        f"{row['model_label']}: {row['nonfinite_metric_count']} success runs had nonfinite val/test metrics and were excluded from mean/std summaries"
        for row in model_summary
        if row.get("nonfinite_metric_count", 0) > 0
    ]

    note = build_group_note_markdown(
        group_name=group_name,
        created_at=payload["created_at"],
        objective="Compare EML and external baselines under common synthetic, calibration, and stress-boundary settings.",
        variants=[row["model_label"] for row in model_summary],
        seed_count=len(sorted({row["seed"] for row in rows})),
        success_summary=[
            f"{row['model_label']}: success_rate={row['success_rate']:.2f}, finite_metric_successes={row.get('finite_metric_success_count')}, mean_test_loss={row['mean_test_loss']}, std_test_loss={row['std_test_loss']}, runtime={row['mean_runtime_seconds']}"
            for row in model_summary
        ],
        failure_modes=[
            (
                f"{row['model_label']}: "
                f"{sum(1 for item in rows if item['model_label'] == row['model_label'] and item['status'] != 'success')} failures, "
                f"{row.get('nonfinite_metric_count', 0)} nonfinite-metric successes"
            )
            for row in model_summary
        ],
        observations=[
            f"{row['objective_name']} / {row['model_label']}: mean_test_loss={row['mean_test_loss']}, std={row['std_test_loss']}"
            for row in function_summary
        ] + search_observations + recipe_observations + metric_anomaly_observations,
        next_step="Use stress-boundary and external-baseline tables directly in the paper draft, then decide whether extrapolation is still needed.",
        function_families=[
            f"{row['objective_name']} ({row['diagnostic_axis']}, {row['difficulty_level']})"
            for row in function_summary
            if row["model_label"] == function_summary[0]["model_label"]
        ] if function_summary else [],
        domain_summary=[
            f"{row['model_label']}: success_rate={row['success_rate']:.2f}, mean_test_loss={row['mean_test_loss']}, std_test_loss={row['std_test_loss']}"
            for row in axis_summary
            if row["diagnostic_axis"] == "domain-hard"
        ],
        overflow_summary=[
            f"{row['model_label']}: success_rate={row['success_rate']:.2f}, mean_test_loss={row['mean_test_loss']}, mean_clip_hit_rate={row['mean_clip_hit_rate']}"
            for row in axis_summary
            if row["diagnostic_axis"] in {"overflow-hard", "stress-overflow"}
        ],
        failure_attribution=[
            f"{row['objective_name']} / {row['model_label']}: median_first_nonfinite_epoch={row['median_first_nonfinite_epoch']}"
            for row in function_summary
            if row["median_first_nonfinite_epoch"] is not None
        ],
        failure_mode_breakdown=[
            f"{row['overflow_failure_mode']} / {row['model_label']}: success_rate={row['success_rate']:.2f}, mean_test_loss={row['mean_test_loss']}"
            for row in failure_mode_summary
        ],
        clip_range_sensitivity=[
            f"{row['objective_name']} / {row['model_label']} / c={row['configured_clip_value']}: success_rate={row['success_rate']:.2f}, mean_test_loss={row['mean_test_loss']}, mean_clip_hit_rate={row['mean_clip_hit_rate']}"
            for row in clip_scan_summary
        ],
        tradeoff_interpretation=[
            "Compare success rate, mean test loss, runtime, and clip hit rate together before claiming one family is stronger.",
            "Treat KAN and PySR as external positioning baselines, not theoretical opponents of the EML failure analysis.",
        ],
        decision_for_anneal_schedule=[
            "Only use anneal as a supporting baseline after the fixed clipping window is calibrated.",
            *[
                f"{row['objective_name']} / {row['anneal_schedule']}: mean_test_loss={row['mean_test_loss']}, mean_clip_hit_rate={row['mean_clip_hit_rate']}"
                for row in schedule_scan_summary
            ],
        ],
        working_clip_window=[
            f"{row['objective_name']} / {row['model_label']}: candidate c={row['configured_clip_value']}"
            for row in clip_scan_summary
            if row["mean_clip_hit_rate"] is not None and row["mean_clip_hit_rate"] <= 0.05 and row["mean_test_loss"] is not None
        ],
        calibration_decision=[
            "Prefer the smallest clip value that drives clip hit rate near zero without a further material loss improvement at larger c.",
        ],
        anneal_readiness=[
            "Stress benchmark should decide whether calibrated fixed clipping has unique value beyond posonly.",
            *[
                f"stress coeff={row['stress_exp_coeff']} / {row['model_label']}: success_rate={row['success_rate']:.2f}, mean_test_loss={row['mean_test_loss']}"
                for row in stress_summary
            ],
        ],
        external_baseline_summary=[
            f"{row['model_label']}: family={row['model_family']}, finite_metric_successes={row.get('finite_metric_success_count')}, mean_test_loss={row['mean_test_loss']}, std_test_loss={row['std_test_loss']}, runtime={row['mean_runtime_seconds']}"
            for row in model_summary
            if row["model_family"] in {"mlp", "kan", "pysr"}
        ],
        stress_boundary_summary=[
            f"coeff={row['stress_exp_coeff']} / {row['model_label']}: success_rate={row['success_rate']:.2f}, finite_metric_successes={row.get('finite_metric_success_count')}, mean_test_loss={row['mean_test_loss']}, mean_clip_hit_rate={row['mean_clip_hit_rate']}"
            for row in stress_summary
        ],
    )
    write_group_note(notes_dir, group_name, note, payload)
    sync_cards_from_runs(notes_dir, runs_dir)
    write_notes_index(notes_dir, runs_dir)
    return groups_dir
