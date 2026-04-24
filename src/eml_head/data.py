from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import DataConfig, TrainConfig


def _soft_log(x: torch.Tensor, scale: float, bias: float, eps: float = 1e-3) -> torch.Tensor:
    return torch.log(torch.nn.functional.softplus(scale * x + bias) + eps)


def _safe_exp(x: torch.Tensor, scale: float, bias: float, clip_value: float = 5.0) -> torch.Tensor:
    return torch.exp(torch.clamp(scale * x + bias, min=-clip_value, max=clip_value))


@dataclass(frozen=True)
class FunctionSpec:
    name: str
    difficulty_level: str
    diagnostic_axis: str
    overflow_failure_mode: str | None
    stress_exp_coeff: float | None
    function: callable


def _stress_overflow_function(exp_coeff: float) -> FunctionSpec:
    return FunctionSpec(
        name=f"stress_overflow_coef_{_float_to_token(exp_coeff)}",
        difficulty_level="stress",
        diagnostic_axis="stress-overflow",
        overflow_failure_mode="stress-boundary",
        stress_exp_coeff=exp_coeff,
        function=lambda x: _safe_exp(x, exp_coeff, 0.55, clip_value=9.0) - _soft_log(x, 0.75, 1.2) + 0.12 * x.square(),
    )


def _stress_function_for_base(base_name: str, exp_coeff: float) -> FunctionSpec:
    if base_name == "hard_overflow_c":
        return FunctionSpec(
            name=f"stress_{base_name}_coef_{_float_to_token(exp_coeff)}",
            difficulty_level="stress",
            diagnostic_axis="stress-overflow",
            overflow_failure_mode="overflow-baseline",
            stress_exp_coeff=exp_coeff,
            function=lambda x: _safe_exp(x, exp_coeff, 0.6, clip_value=7.0) - _soft_log(x, 0.75, 1.2) + 0.15 * x.square(),
        )
    if base_name == "overflow_clip_sensitive":
        return FunctionSpec(
            name=f"stress_{base_name}_coef_{_float_to_token(exp_coeff)}",
            difficulty_level="stress",
            diagnostic_axis="stress-overflow",
            overflow_failure_mode="clip-sensitive-expressivity",
            stress_exp_coeff=exp_coeff,
            function=lambda x: _safe_exp(x, exp_coeff, 0.55, clip_value=9.0) - _soft_log(x, 0.75, 1.2) + 0.12 * x.square(),
        )
    if base_name == "overflow_early_fail":
        return FunctionSpec(
            name=f"stress_{base_name}_coef_{_float_to_token(exp_coeff)}",
            difficulty_level="stress",
            diagnostic_axis="stress-overflow",
            overflow_failure_mode="early-nonfinite",
            stress_exp_coeff=exp_coeff,
            function=lambda x: _safe_exp(x, exp_coeff, 0.9, clip_value=8.0) - _soft_log(x, 0.6, 1.0),
        )
    if base_name == "overflow_high_grad":
        return FunctionSpec(
            name=f"stress_{base_name}_coef_{_float_to_token(exp_coeff)}",
            difficulty_level="stress",
            diagnostic_axis="stress-overflow",
            overflow_failure_mode="high-gradient-trainable",
            stress_exp_coeff=exp_coeff,
            function=lambda x: _safe_exp(x, exp_coeff, 0.3, clip_value=7.0) - _soft_log(x, 0.7, 1.15) + 0.08 * x.square(),
        )
    raise ValueError(f"Unsupported stress base function: {base_name}")


def _float_to_token(value: float) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def _token_to_float(token: str) -> float:
    return float(token.replace("m", "-").replace("p", "."))


STATIC_FUNCTION_REGISTRY: dict[str, FunctionSpec] = {
    "easy_domain_a": FunctionSpec(
        name="easy_domain_a",
        difficulty_level="easy",
        diagnostic_axis="domain-hard",
        overflow_failure_mode=None,
        stress_exp_coeff=None,
        function=lambda x: _safe_exp(x, 0.8, 0.1) - _soft_log(x, 0.45, 0.95),
    ),
    "easy_overflow_a": FunctionSpec(
        name="easy_overflow_a",
        difficulty_level="easy",
        diagnostic_axis="overflow-hard",
        overflow_failure_mode="overflow-baseline",
        stress_exp_coeff=None,
        function=lambda x: 0.8 * x + _safe_exp(x, 0.85, 0.25),
    ),
    "medium_domain_b": FunctionSpec(
        name="medium_domain_b",
        difficulty_level="medium",
        diagnostic_axis="domain-hard",
        overflow_failure_mode=None,
        stress_exp_coeff=None,
        function=lambda x: _safe_exp(x, 1.0, 0.2) - _soft_log(x, 1.35, -1.0),
    ),
    "medium_overflow_b": FunctionSpec(
        name="medium_overflow_b",
        difficulty_level="medium",
        diagnostic_axis="overflow-hard",
        overflow_failure_mode="overflow-baseline",
        stress_exp_coeff=None,
        function=lambda x: _safe_exp(x, 1.8, 0.4, clip_value=6.0) - _soft_log(x, 0.7, 1.1),
    ),
    "hard_domain_c": FunctionSpec(
        name="hard_domain_c",
        difficulty_level="hard",
        diagnostic_axis="domain-hard",
        overflow_failure_mode=None,
        stress_exp_coeff=None,
        function=lambda x: _safe_exp(x, 1.1, -0.2) - torch.log(
            torch.nn.functional.softplus(_safe_exp(x, 0.45, -0.3, clip_value=3.0) - 0.9) + 1e-3
        ),
    ),
    "hard_overflow_c": FunctionSpec(
        name="hard_overflow_c",
        difficulty_level="hard",
        diagnostic_axis="overflow-hard",
        overflow_failure_mode="overflow-baseline",
        stress_exp_coeff=None,
        function=lambda x: _safe_exp(x, 2.4, 0.6, clip_value=7.0) - _soft_log(x, 0.75, 1.2) + 0.15 * x.square(),
    ),
    "overflow_early_fail": FunctionSpec(
        name="overflow_early_fail",
        difficulty_level="followup",
        diagnostic_axis="overflow-hard",
        overflow_failure_mode="early-nonfinite",
        stress_exp_coeff=None,
        function=lambda x: _safe_exp(x, 2.9, 0.9, clip_value=8.0) - _soft_log(x, 0.6, 1.0),
    ),
    "overflow_high_grad": FunctionSpec(
        name="overflow_high_grad",
        difficulty_level="followup",
        diagnostic_axis="overflow-hard",
        overflow_failure_mode="high-gradient-trainable",
        stress_exp_coeff=None,
        function=lambda x: _safe_exp(x, 2.1, 0.3, clip_value=7.0) - _soft_log(x, 0.7, 1.15) + 0.08 * x.square(),
    ),
    "overflow_clip_sensitive": FunctionSpec(
        name="overflow_clip_sensitive",
        difficulty_level="followup",
        diagnostic_axis="overflow-hard",
        overflow_failure_mode="clip-sensitive-expressivity",
        stress_exp_coeff=None,
        function=lambda x: _safe_exp(x, 2.8, 0.55, clip_value=9.0) - _soft_log(x, 0.75, 1.2) + 0.12 * x.square(),
    ),
    "medium_eml_combo": FunctionSpec(
        name="medium_eml_combo",
        difficulty_level="medium",
        diagnostic_axis="domain-hard",
        overflow_failure_mode=None,
        stress_exp_coeff=None,
        function=lambda x: _safe_exp(x, 1.2, 0.3) - _soft_log(x, 0.8, 1.1),
    ),
}


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    full_x: torch.Tensor
    full_y: torch.Tensor
    function_name: str
    difficulty_level: str
    diagnostic_axis: str
    overflow_failure_mode: str | None
    stress_exp_coeff: float | None
    x_range: list[float]


def make_stress_function_name(exp_coeff: float, base_function_name: str | None = None) -> str:
    if base_function_name:
        return f"stress_{base_function_name}_coef_{_float_to_token(exp_coeff)}"
    return f"stress_overflow_coef_{_float_to_token(exp_coeff)}"


def get_function_spec(function_name: str) -> FunctionSpec:
    if function_name in STATIC_FUNCTION_REGISTRY:
        return STATIC_FUNCTION_REGISTRY[function_name]
    if function_name.startswith("stress_") and "_coef_" in function_name and not function_name.startswith("stress_overflow_coef_"):
        base_name, token = function_name.removeprefix("stress_").rsplit("_coef_", 1)
        return _stress_function_for_base(base_name, _token_to_float(token))
    if function_name.startswith("stress_overflow_coef_"):
        token = function_name.removeprefix("stress_overflow_coef_")
        return _stress_overflow_function(_token_to_float(token))
    raise ValueError(f"Unsupported function: {function_name}")


def target_function(x: torch.Tensor, function_name: str) -> torch.Tensor:
    return get_function_spec(function_name).function(x)


def build_dataloaders(data_cfg: DataConfig, train_cfg: TrainConfig, seed: int) -> DataBundle:
    generator = torch.Generator().manual_seed(seed)
    spec = get_function_spec(data_cfg.function_name)
    start, end = data_cfg.x_range
    x = torch.linspace(start, end, steps=data_cfg.num_samples, dtype=torch.float32).unsqueeze(-1)
    y = spec.function(x)

    permutation = torch.randperm(data_cfg.num_samples, generator=generator)
    x = x[permutation]
    y = y[permutation]

    train_end = math.floor(data_cfg.num_samples * data_cfg.train_ratio)
    val_end = train_end + math.floor(data_cfg.num_samples * data_cfg.val_ratio)

    splits = [
        TensorDataset(x[:train_end], y[:train_end]),
        TensorDataset(x[train_end:val_end], y[train_end:val_end]),
        TensorDataset(x[val_end:], y[val_end:]),
    ]

    train_loader = DataLoader(splits[0], batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(splits[1], batch_size=train_cfg.batch_size, shuffle=False)
    test_loader = DataLoader(splits[2], batch_size=train_cfg.batch_size, shuffle=False)
    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        full_x=x,
        full_y=y,
        function_name=spec.name,
        difficulty_level=spec.difficulty_level,
        diagnostic_axis=spec.diagnostic_axis,
        overflow_failure_mode=spec.overflow_failure_mode,
        stress_exp_coeff=spec.stress_exp_coeff,
        x_range=list(data_cfg.x_range),
    )
