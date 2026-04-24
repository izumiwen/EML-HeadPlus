from __future__ import annotations

from pathlib import Path
from .trainer import run_experiment, run_sweep, aggregate_group
from .config import load_config

class EMLPipeline:
    """
    High-level Pipeline for EML experiments.
    Orchestrates Data Preparation, Training, Evaluation, and Export.
    """
    def __init__(self, project_root: Path):
        self.project_root = project_root

    def run_stage(self, config_path: str):
        """
        Executes a complete stage of the pipeline based on the provided config.
        In a full implementation, this could be broken down into:
        1. self.preprocess()
        2. self.train()
        3. self.evaluate()
        4. self.export()
        """
        path = self.project_root / config_path if not Path(config_path).is_absolute() else Path(config_path)
        config = load_config(path)
        
        # Currently, run_experiment handles the full lifecycle internally.
        # Future refactoring will split these into explicit methods.
        run_experiment(config, path, self.project_root)

    def sweep_stage(self, config_path: str):
        path = self.project_root / config_path if not Path(config_path).is_absolute() else Path(config_path)
        config = load_config(path)
        
        run_sweep(config, path, self.project_root)
        if config.experiment.group_name:
            aggregate_group(config.experiment.group_name, self.project_root)
