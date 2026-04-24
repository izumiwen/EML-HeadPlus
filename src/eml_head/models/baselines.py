from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..config import Config
from ..data import DataBundle


@dataclass
class ExternalBaselineResult:
    predictions: dict[str, np.ndarray]
    val_loss: float | None
    test_loss: float | None
    best_epoch: int
    status: str
    failure_type: str | None
    stats: dict[str, Any]
    formula: str
    checkpoint_payload: Any


def dependency_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def train_kan_baseline(data: DataBundle, config: Config) -> ExternalBaselineResult:
    try:
        kan_module = importlib.import_module("kan")
    except Exception as exc:
        raise RuntimeError("KAN baseline requested but `kan` is not installed.") from exc

    KAN = getattr(kan_module, "KAN")
    width = list(config.model.kan_width or [1, config.model.hidden_dim, 1])
    model = KAN(
        width=list(width),
        grid=config.model.kan_grid,
        k=config.model.kan_k,
        seed=config.seed,
        device="cpu",
        auto_save=False,
    )

    dataset = {
        "train_input": data.train_loader.dataset.tensors[0],
        "train_label": data.train_loader.dataset.tensors[1],
        "test_input": data.val_loader.dataset.tensors[0],
        "test_label": data.val_loader.dataset.tensors[1],
    }
    effective_batch = min(
        config.train.batch_size,
        int(dataset["train_input"].shape[0]),
        int(dataset["test_input"].shape[0]),
    )
    train_kwargs = {
        "opt": "Adam",
        "steps": config.train.epochs,
        "lr": config.train.lr,
        "batch": effective_batch,
    }
    history = model.fit(dataset, **train_kwargs)

    val_input = data.val_loader.dataset.tensors[0]
    test_input = data.test_loader.dataset.tensors[0]
    full_input = data.full_x
    with torch.no_grad():
        val_pred = model(val_input).detach().cpu().numpy()
        test_pred = model(test_input).detach().cpu().numpy()
        full_pred = model(full_input).detach().cpu().numpy()

    val_target = data.val_loader.dataset.tensors[1].detach().cpu().numpy()
    test_target = data.test_loader.dataset.tensors[1].detach().cpu().numpy()
    val_loss = float(np.mean((val_pred - val_target) ** 2))
    test_loss = float(np.mean((test_pred - test_target) ** 2))
    best_epoch = config.train.epochs
    if isinstance(history, dict):
        test_curve = history.get("test_loss") or history.get("test_loss_all")
        if test_curve:
            best_epoch = int(np.argmin(test_curve)) + 1

    return ExternalBaselineResult(
        predictions={"val": val_pred, "test": test_pred, "full": full_pred},
        val_loss=val_loss,
        test_loss=test_loss,
        best_epoch=best_epoch,
        status="success",
        failure_type=None,
        stats={
            "history_keys": sorted(history.keys()) if isinstance(history, dict) else [],
            "kan_width": width,
            "kan_grid": config.model.kan_grid,
            "kan_k": config.model.kan_k,
            "output_finite_ratio": float(np.isfinite(test_pred).mean()),
            "output_nonfinite_count": float((~np.isfinite(test_pred)).sum()),
        },
        formula=f"KAN(width={width}, grid={config.model.kan_grid}, k={config.model.kan_k})",
        checkpoint_payload=history,
    )


def train_pysr_baseline(data: DataBundle, config: Config) -> ExternalBaselineResult:
    try:
        pysr_module = importlib.import_module("pysr")
    except Exception as exc:
        raise RuntimeError("PySR baseline requested but `pysr` is not installed.") from exc

    PySRRegressor = getattr(pysr_module, "PySRRegressor")
    train_x = data.train_loader.dataset.tensors[0].detach().cpu().numpy()
    train_y = data.train_loader.dataset.tensors[1].detach().cpu().numpy().reshape(-1)
    val_x = data.val_loader.dataset.tensors[0].detach().cpu().numpy()
    val_y = data.val_loader.dataset.tensors[1].detach().cpu().numpy().reshape(-1)
    test_x = data.test_loader.dataset.tensors[0].detach().cpu().numpy()
    test_y = data.test_loader.dataset.tensors[1].detach().cpu().numpy().reshape(-1)
    full_x = data.full_x.detach().cpu().numpy()

    model = PySRRegressor(
        niterations=config.model.pysr_niterations,
        populations=config.model.pysr_populations,
        maxsize=config.model.pysr_maxsize,
        binary_operators=config.model.pysr_binary_operators,
        unary_operators=config.model.pysr_unary_operators,
        progress=False,
        verbosity=0,
        random_state=config.seed,
        deterministic=True,
        parallelism="serial",
        timeout_in_seconds=(config.model.pysr_timeout_in_seconds or None),
    )
    model.fit(train_x, train_y)
    val_pred = model.predict(val_x)
    test_pred = model.predict(test_x)
    full_pred = model.predict(full_x)
    val_loss = float(np.mean((val_pred.reshape(-1) - val_y) ** 2))
    test_loss = float(np.mean((test_pred.reshape(-1) - test_y) ** 2))
    equation = "PySR equation unavailable"
    if hasattr(model, "sympy"):
        try:
            equation = str(model.sympy())
        except Exception:
            equation = "PySR equation unavailable"

    return ExternalBaselineResult(
        predictions={"val": val_pred.reshape(-1, 1), "test": test_pred.reshape(-1, 1), "full": full_pred.reshape(-1, 1)},
        val_loss=val_loss,
        test_loss=test_loss,
        best_epoch=config.model.pysr_niterations,
        status="success",
        failure_type=None,
        stats={
            "output_finite_ratio": float(np.isfinite(test_pred).mean()),
            "output_nonfinite_count": float((~np.isfinite(test_pred)).sum()),
            "pysr_niterations": config.model.pysr_niterations,
            "pysr_maxsize": config.model.pysr_maxsize,
        },
        formula=equation,
        checkpoint_payload={"equation": equation},
    )
