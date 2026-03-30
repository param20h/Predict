"""
PREDICT - Configuration Loader
Loads config.yaml and provides typed access to all settings.
"""

import os
import yaml
from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.resolve()


def load_config(config_path: str = None) -> dict:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config file. Defaults to project root config.yaml.

    Returns:
        Configuration dictionary.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Resolve relative paths to absolute
    for key, val in config.get("paths", {}).items():
        config["paths"][key] = str(PROJECT_ROOT / val)

    return config


def get_device():
    """Get the best available compute device."""
    import torch

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[PREDICT] Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"[PREDICT] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("[PREDICT] WARNING: No GPU found. Using CPU (training will be slow).")

    return device


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# Load default config on import
_config = None


def get_config() -> dict:
    """Get the global config singleton."""
    global _config
    if _config is None:
        _config = load_config()
    return _config
