from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SweepConfig:
    seeds: list[int] = field(default_factory=list)
    model_families: list[str] = field(default_factory=list)
    variants: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)
    stress_functions: list[str] = field(default_factory=list)
    templates: list[str] = field(default_factory=list)
    clip_values: list[float] = field(default_factory=list)
    clip_scan_functions: list[str] = field(default_factory=list)
    clip_scan_variants: list[str] = field(default_factory=list)
    anneal_schedules: list[str] = field(default_factory=list)
    schedule_functions: list[str] = field(default_factory=list)
    stress_exp_coeffs: list[float] = field(default_factory=list)
    stress_x_ranges: list[list[float]] = field(default_factory=list)
    stress_init_gains: list[float] = field(default_factory=list)


@dataclass
class ExperimentConfig:
    name: str
    tags: list[str]
    group_name: str | None = None
    sweep: SweepConfig = field(default_factory=SweepConfig)


@dataclass
class DataConfig:
    function_name: str
    x_range: list[float]
    num_samples: int
    train_ratio: float
    val_ratio: float


@dataclass
class AnnealConfig:
    enabled: bool = False
    start_clip: float = 2.0
    end_clip: float = 5.0
    schedule: str = "linear"


@dataclass
class ModelConfig:
    variant: str
    hidden_dim: int
    clip_value: float
    eps: float
    family: str = "eml"
    init_gain: float = 0.5
    template_id: str = "eml1"
    mlp_hidden_dims: list[int] = field(default_factory=list)
    kan_width: list[int] = field(default_factory=list)
    kan_grid: int = 3
    kan_k: int = 3
    pysr_binary_operators: list[str] = field(default_factory=lambda: ["+", "-", "*", "/"])
    pysr_unary_operators: list[str] = field(default_factory=lambda: ["exp", "log", "square"])
    pysr_niterations: int = 40
    pysr_populations: int = 8
    pysr_maxsize: int = 20
    pysr_timeout_in_seconds: int = 0
    anneal: AnnealConfig = field(default_factory=AnnealConfig)


@dataclass
class RefinementConfig:
    enabled: bool = False
    epochs: int = 50
    lr: float = 5e-4
    target_variant: str = "stable"
    final_clip: float = 8.0
    warm_restart_epochs: int = 20
    warm_restart_lr: float = 5e-4
    lbfgs_enabled: bool = False
    lbfgs_max_iter: int = 100
    affine_calibration: bool = False
    calibration_split: str = "trainval"


@dataclass
class SearchConfig:
    enabled: bool = False
    templates: list[str] = field(default_factory=list)
    operators: list[str] = field(default_factory=list)
    beam_top_k: int = 3
    multistart_k: int = 1
    selection_metric: str = "val_loss_best"


@dataclass
class TrainConfig:
    lr: float
    epochs: int
    batch_size: int
    grad_clip: float
    weight_decay: float
    log_every: int


@dataclass
class Config:
    experiment: ExperimentConfig
    seed: int
    data: DataConfig
    model: ModelConfig
    train: TrainConfig
    refinement: RefinementConfig = field(default_factory=RefinementConfig)
    search: SearchConfig = field(default_factory=SearchConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def clone_with_overrides(
        self,
        *,
        seed: int | None = None,
        family: str | None = None,
        variant: str | None = None,
        template_id: str | None = None,
        function_name: str | None = None,
        clip_value: float | None = None,
        sweep_block: str | None = None,
        anneal_schedule: str | None = None,
        x_range: list[float] | None = None,
        init_gain: float | None = None,
    ) -> "Config":
        cloned = deepcopy(self)
        if seed is not None:
            cloned.seed = seed
        if family is not None:
            cloned.model.family = family
            cloned.experiment.name = f"{cloned.experiment.name}-{family}"
        if variant is not None:
            cloned.model.variant = variant
            cloned.experiment.name = f"{cloned.experiment.name}-{variant}"
        if template_id is not None:
            cloned.model.template_id = template_id
            cloned.experiment.name = f"{cloned.experiment.name}-{template_id}"
        if function_name is not None:
            cloned.data.function_name = function_name
            cloned.experiment.name = f"{cloned.experiment.name}-{function_name}"
        if x_range is not None:
            cloned.data.x_range = list(x_range)
            range_label = "to".join(str(value).replace(".", "p").replace("-", "m") for value in x_range)
            cloned.experiment.name = f"{cloned.experiment.name}-x{range_label}"
        if clip_value is not None:
            cloned.model.clip_value = clip_value
            if cloned.model.variant == "anneal":
                cloned.model.anneal.end_clip = clip_value
            clip_label = str(clip_value).replace(".", "p")
            cloned.experiment.name = f"{cloned.experiment.name}-c{clip_label}"
        if anneal_schedule is not None:
            cloned.model.anneal.schedule = anneal_schedule
            cloned.experiment.name = f"{cloned.experiment.name}-{anneal_schedule}"
        if init_gain is not None:
            cloned.model.init_gain = init_gain
            gain_label = str(init_gain).replace(".", "p")
            cloned.experiment.name = f"{cloned.experiment.name}-g{gain_label}"
        if sweep_block is not None:
            cloned.experiment.tags = [*cloned.experiment.tags, sweep_block]
        return cloned


def load_config(path: str | Path) -> Config:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    experiment_raw = raw["experiment"]
    model_raw = raw["model"]
    return Config(
        experiment=ExperimentConfig(
            name=experiment_raw["name"],
            tags=experiment_raw["tags"],
            group_name=experiment_raw.get("group_name"),
            sweep=SweepConfig(**experiment_raw.get("sweep", {})),
        ),
        seed=raw["seed"],
        data=DataConfig(**raw["data"]),
        model=ModelConfig(
            family=model_raw.get("family", "eml"),
            variant=model_raw["variant"],
            hidden_dim=model_raw["hidden_dim"],
            init_gain=model_raw.get("init_gain", 0.5),
            template_id=model_raw.get("template_id", "eml1"),
            clip_value=model_raw["clip_value"],
            eps=model_raw["eps"],
            mlp_hidden_dims=model_raw.get("mlp_hidden_dims", []),
            kan_width=model_raw.get("kan_width", []),
            kan_grid=model_raw.get("kan_grid", 3),
            kan_k=model_raw.get("kan_k", 3),
            pysr_binary_operators=model_raw.get("pysr_binary_operators", ["+", "-", "*", "/"]),
            pysr_unary_operators=model_raw.get("pysr_unary_operators", ["exp", "log", "square"]),
            pysr_niterations=model_raw.get("pysr_niterations", 40),
            pysr_populations=model_raw.get("pysr_populations", 8),
            pysr_maxsize=model_raw.get("pysr_maxsize", 20),
            pysr_timeout_in_seconds=model_raw.get("pysr_timeout_in_seconds", 0),
            anneal=AnnealConfig(**model_raw.get("anneal", {})),
        ),
        train=TrainConfig(**raw["train"]),
        refinement=RefinementConfig(**raw.get("refinement", {})),
        search=SearchConfig(**raw.get("search", {})),
    )
