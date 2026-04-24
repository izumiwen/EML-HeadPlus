from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from ..config import ModelConfig


class BaseTorchRegressor(nn.Module):
    model_family = "torch"

    def set_epoch(self, epoch_index: int, total_epochs: int) -> None:
        del epoch_index, total_epochs

    def set_manual_clip(self, clip_value: float) -> None:
        del clip_value

    @property
    def current_clip_value(self) -> float | None:
        return None

    def export_formula(self, decimal_places: int = 4) -> str:
        del decimal_places
        return self.__class__.__name__


class EMLRegressor(BaseTorchRegressor):
    model_family = "eml"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.variant = config.variant
        self.template_id = config.template_id
        self.base_clip_value = config.clip_value
        self._current_clip_value = config.clip_value
        self.eps = config.eps
        self.anneal_enabled = config.anneal.enabled
        self.anneal_start_clip = config.anneal.start_clip
        self.anneal_end_clip = config.anneal.end_clip
        self.anneal_schedule = config.anneal.schedule
        template_nodes, poly_degree = _template_spec(self.template_id)
        self.num_nodes = template_nodes
        self.poly_degree = poly_degree
        self.x_branches = nn.ModuleList([self._build_branch(config.hidden_dim) for _ in range(self.num_nodes)])
        self.y_branches = nn.ModuleList([self._build_branch(config.hidden_dim) for _ in range(self.num_nodes)])
        self.poly_coefficients = nn.Parameter(torch.zeros(self.poly_degree + 1)) if self.poly_degree >= 0 else None

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=config.init_gain)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _build_branch(hidden_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    @property
    def current_clip_value(self) -> float:
        return self._current_clip_value

    def set_epoch(self, epoch_index: int, total_epochs: int) -> None:
        if self.variant != "anneal" or not self.anneal_enabled or total_epochs <= 1:
            self._current_clip_value = self.base_clip_value
            return
        fraction = epoch_index / (total_epochs - 1)
        if self.anneal_schedule == "front_loaded":
            if fraction <= 0.4:
                progress = fraction / 0.4
                target_fraction = 0.8 * progress
            else:
                progress = (fraction - 0.4) / 0.6
                target_fraction = 0.8 + 0.2 * progress
        elif self.anneal_schedule == "late_release":
            if fraction <= 0.6:
                progress = fraction / 0.6
                target_fraction = 0.2 * progress
            else:
                progress = (fraction - 0.6) / 0.4
                target_fraction = 0.2 + 0.8 * progress
        else:
            target_fraction = fraction
        self._current_clip_value = self.anneal_start_clip + (
            self.anneal_end_clip - self.anneal_start_clip
        ) * target_fraction

    def set_manual_clip(self, clip_value: float) -> None:
        self._current_clip_value = clip_value

    def _apply_operator(self, x_branch: torch.Tensor, y_branch: torch.Tensor) -> torch.Tensor:
        if self.variant == "raw":
            return torch.exp(x_branch) - torch.log(y_branch)
        if self.variant == "posonly":
            return torch.exp(x_branch) - torch.log(torch.nn.functional.softplus(y_branch) + self.eps)
        if self.variant in {"stable", "anneal"}:
            clipped = torch.clamp(x_branch, min=-self._current_clip_value, max=self._current_clip_value)
            return torch.exp(clipped) - torch.log(torch.nn.functional.softplus(y_branch) + self.eps)
        if self.variant == "softclip":
            softclipped = self._current_clip_value * torch.tanh(x_branch / max(self._current_clip_value, 1e-6))
            return torch.exp(softclipped) - torch.log(torch.nn.functional.softplus(y_branch) + self.eps)
        if self.variant == "safeexp":
            exp_c = math.exp(self._current_clip_value)
            safeexp = torch.where(
                x_branch <= self._current_clip_value,
                torch.exp(x_branch),
                exp_c * (1.0 + x_branch - self._current_clip_value),
            )
            return safeexp - torch.log(torch.nn.functional.softplus(y_branch) + self.eps)
        raise ValueError(f"Unsupported variant: {self.variant}")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        node_outputs = []
        x_branch_outputs = []
        y_branch_outputs = []
        x_peaks = []
        y_peaks = []
        clip_rates = []
        for x_branch_module, y_branch_module in zip(self.x_branches, self.y_branches):
            x_branch = x_branch_module(x)
            y_branch = y_branch_module(x)
            x_branch_outputs.append(x_branch)
            y_branch_outputs.append(y_branch)
            node_outputs.append(self._apply_operator(x_branch, y_branch))
            x_peaks.append(float(x_branch.abs().max().detach().cpu()))
            y_peaks.append(float(y_branch.abs().max().detach().cpu()))
            if self.variant in {"stable", "anneal", "softclip"}:
                clip_rates.append(float((x_branch.abs() > self._current_clip_value).float().mean().detach().cpu()))
            elif self.variant == "safeexp":
                clip_rates.append(float((x_branch > self._current_clip_value).float().mean().detach().cpu()))
        output = sum(node_outputs)
        if self.poly_degree >= 1 and self.poly_coefficients is not None:
            output = output + self.poly_coefficients[1] * x
        if self.poly_degree >= 2 and self.poly_coefficients is not None:
            output = output + self.poly_coefficients[2] * x.square()
        if self.poly_degree >= 0 and self.poly_coefficients is not None:
            output = output + self.poly_coefficients[0]
        finite_mask = torch.isfinite(output)
        clip_hit_rate = float("nan")
        if clip_rates:
            clip_hit_rate = float(sum(clip_rates) / len(clip_rates))
        stats = {
            "x_branch_min": float(min(branch.min().detach().cpu() for branch in x_branch_outputs)),
            "x_branch_max": float(max(branch.max().detach().cpu() for branch in x_branch_outputs)),
            "y_branch_min": float(min(branch.min().detach().cpu() for branch in y_branch_outputs)),
            "y_branch_max": float(max(branch.max().detach().cpu() for branch in y_branch_outputs)),
            "x_branch_peak_abs": max(x_peaks, default=0.0),
            "y_branch_peak_abs": max(y_peaks, default=0.0),
            "output_finite_ratio": float(finite_mask.float().mean().detach().cpu()),
            "output_nonfinite_count": float((~finite_mask).sum().detach().cpu()),
            "clip_value": float(self._current_clip_value),
            "clip_hit_rate": clip_hit_rate,
        }
        return output, stats

    def export_formula(self, decimal_places: int = 4) -> str:
        def affine_from_branch(branch: nn.Sequential) -> tuple[float, float]:
            first = branch[0]
            second = branch[2]
            w1 = float(first.weight.detach().cpu().mean())
            b1 = float(first.bias.detach().cpu().mean())
            w2 = float(second.weight.detach().cpu().mean())
            b2 = float(second.bias.detach().cpu().mean())
            return w1 * w2, b1 * w2 + b2

        node_terms = []
        for index, (x_branch, y_branch) in enumerate(zip(self.x_branches, self.y_branches), start=1):
            x_scale, x_bias = affine_from_branch(x_branch)
            y_scale, y_bias = affine_from_branch(y_branch)
            x_term = f"{x_scale:.{decimal_places}f} * x + {x_bias:.{decimal_places}f}"
            y_term = f"{y_scale:.{decimal_places}f} * x + {y_bias:.{decimal_places}f}"
            if self.variant == "raw":
                node_formula = f"exp({x_term}) - log({y_term})"
            elif self.variant == "posonly":
                node_formula = f"exp({x_term}) - log(softplus({y_term}) + {self.eps:.{decimal_places}f})"
            elif self.variant in {"stable", "anneal"}:
                node_formula = (
                    f"exp(clamp({x_term}, -{self._current_clip_value:.{decimal_places}f}, "
                    f"{self._current_clip_value:.{decimal_places}f})) - "
                    f"log(softplus({y_term}) + {self.eps:.{decimal_places}f})"
                )
            elif self.variant == "softclip":
                node_formula = (
                    f"exp({self._current_clip_value:.{decimal_places}f} * tanh(({x_term}) / "
                    f"{self._current_clip_value:.{decimal_places}f})) - "
                    f"log(softplus({y_term}) + {self.eps:.{decimal_places}f})"
                )
            elif self.variant == "safeexp":
                node_formula = (
                    f"safeexp({x_term}; c={self._current_clip_value:.{decimal_places}f}) - "
                    f"log(softplus({y_term}) + {self.eps:.{decimal_places}f})"
                )
            else:
                node_formula = f"unsupported({self.variant})"
            node_terms.append(node_formula if self.num_nodes == 1 else f"node{index}={node_formula}")

        formula_terms = [term.split("=", 1)[-1] if self.num_nodes == 1 else term for term in node_terms]
        if self.num_nodes == 1:
            formula = formula_terms[0]
        else:
            formula = " + ".join(term.split("=", 1)[-1] for term in node_terms)
        poly_terms = []
        if self.poly_coefficients is not None:
            coeffs = self.poly_coefficients.detach().cpu().tolist()
            poly_terms.append(f"{coeffs[0]:.{decimal_places}f}")
            if self.poly_degree >= 1:
                poly_terms.append(f"{coeffs[1]:.{decimal_places}f} * x")
            if self.poly_degree >= 2:
                poly_terms.append(f"{coeffs[2]:.{decimal_places}f} * x^2")
        poly_formula = " + ".join(poly_terms) if self.poly_degree >= 0 else ""
        if self.template_id == "eml1" and self.poly_degree == 0:
            return formula
        return f"{self.template_id}: {formula}" + (f" + {poly_formula}" if poly_formula else "")


class MLPRegressor(BaseTorchRegressor):
    model_family = "mlp"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dims = config.mlp_hidden_dims or [config.hidden_dim, config.hidden_dim]
        layers: list[nn.Module] = []
        in_dim = 1
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=config.init_gain)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        activations: list[torch.Tensor] = []
        current = x
        for layer in self.network:
            current = layer(current)
            if isinstance(layer, nn.Tanh):
                activations.append(current)
        output = current
        finite_mask = torch.isfinite(output)
        hidden_peak = max((float(act.abs().max().detach().cpu()) for act in activations), default=0.0)
        stats = {
            "representation_peak_abs": hidden_peak,
            "output_finite_ratio": float(finite_mask.float().mean().detach().cpu()),
            "output_nonfinite_count": float((~finite_mask).sum().detach().cpu()),
        }
        return output, stats

    def export_formula(self, decimal_places: int = 4) -> str:
        del decimal_places
        return "MLP(tanh)"


def build_torch_model(config: ModelConfig) -> BaseTorchRegressor:
    family = config.family.lower()
    if family == "eml":
        return EMLRegressor(config)
    if family == "mlp":
        return MLPRegressor(config)
    raise ValueError(f"Unsupported torch model family: {config.family}")


def model_label_from_config(config: ModelConfig) -> str:
    family = config.family.lower()
    if family == "eml":
        return config.variant
    return family


def model_descriptor_from_config(config: ModelConfig) -> dict[str, Any]:
    descriptor: dict[str, Any] = {
        "model_family": config.family.lower(),
        "model_label": model_label_from_config(config),
        "variant": config.variant,
        "init_gain": config.init_gain,
    }
    if config.family.lower() == "eml":
        descriptor["clip_value"] = config.clip_value
        descriptor["anneal_schedule"] = config.anneal.schedule
        descriptor["template_id"] = config.template_id
    if config.family.lower() == "mlp":
        descriptor["mlp_hidden_dims"] = config.mlp_hidden_dims or [config.hidden_dim, config.hidden_dim]
    if config.family.lower() == "kan":
        descriptor["kan_width"] = config.kan_width or [1, config.hidden_dim, 1]
        descriptor["kan_grid"] = config.kan_grid
        descriptor["kan_k"] = config.kan_k
    if config.family.lower() == "pysr":
        descriptor["pysr_niterations"] = config.pysr_niterations
        descriptor["pysr_maxsize"] = config.pysr_maxsize
    return descriptor


def _template_spec(template_id: str) -> tuple[int, int]:
    mapping = {
        "eml1": (1, -1),
        "eml1_affine": (1, 1),
        "eml1_quad": (1, 2),
        "eml2_sum": (2, -1),
        "eml2_sum_affine": (2, 1),
        "eml2_sum_quad": (2, 2),
    }
    if template_id not in mapping:
        raise ValueError(f"Unsupported template_id: {template_id}")
    return mapping[template_id]
