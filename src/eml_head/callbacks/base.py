from __future__ import annotations
from typing import Any

class BaseCallback:
    """
    Observer Pattern: Base class for training callbacks.
    Insert logic at various stages of the training pipeline.
    """
    def on_train_begin(self, config: Any, **kwargs): pass
    def on_epoch_end(self, epoch: int, metrics: dict[str, Any], **kwargs): pass
    def on_train_end(self, results: Any, **kwargs): pass

class LoggingCallback(BaseCallback):
    def on_epoch_end(self, epoch: int, metrics: dict[str, Any], **kwargs):
        # Implementation for logging to MLflow/W&B would go here
        pass
