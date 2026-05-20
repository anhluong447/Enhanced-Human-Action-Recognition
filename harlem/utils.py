import os
import random
import yaml
import torch
import numpy as np
import logging

def load_config(config_path=None):
    """Loads a YAML configuration file."""
    # Find package config folder
    package_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(package_dir)
    
    # Try local workspace config first if not provided
    if config_path is None:
        config_path = os.path.join(project_dir, "config", "default.yaml")
        
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    return config

def setup_logging(level=logging.INFO):
    """Configures system wide logging format."""
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] %(levelname)s [%(name)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

def set_seed(seed=42):
    """Fixes random seeds to guarantee experiment reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Ensure deterministic operations
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
