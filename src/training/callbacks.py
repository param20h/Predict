"""
PREDICT - Training Callbacks
Early stopping, model checkpointing, and learning rate scheduling utilities.
"""

from typing import Optional


class EarlyStopping:
    """Early stopping to halt training when validation metric stops improving.

    Args:
        patience: Number of epochs to wait before stopping.
        min_delta: Minimum change to qualify as improvement.
        mode: 'min' (loss) or 'max' (dice).
    """

    def __init__(self, patience: int = 15, min_delta: float = 0.001, mode: str = "max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.best_value = None
        self.counter = 0
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """Check if training should stop.

        Args:
            value: Current metric value.

        Returns:
            True if training should stop.
        """
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == "max":
            improved = value > (self.best_value + self.min_delta)
        else:
            improved = value < (self.best_value - self.min_delta)

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1

        self.should_stop = self.counter >= self.patience
        return self.should_stop

    def reset(self):
        """Reset the counter."""
        self.best_value = None
        self.counter = 0
        self.should_stop = False


class MetricTracker:
    """Track and aggregate metrics across batches/epochs.

    Usage:
        tracker = MetricTracker()
        for batch in loader:
            tracker.update({"loss": 0.5, "dice": 0.8})
        averages = tracker.average()
        tracker.reset()
    """

    def __init__(self):
        self.metrics = {}
        self.counts = {}

    def update(self, metrics: dict, n: int = 1):
        """Add a batch of metric values."""
        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = 0.0
                self.counts[key] = 0
            self.metrics[key] += value * n
            self.counts[key] += n

    def average(self) -> dict:
        """Compute average of all tracked metrics."""
        return {
            key: self.metrics[key] / max(self.counts[key], 1)
            for key in self.metrics
        }

    def reset(self):
        """Reset all tracked metrics."""
        self.metrics.clear()
        self.counts.clear()
