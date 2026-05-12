"""Shared utility functions for the membrane digital twin project.

Use this module for reusable helpers such as path handling, reproducibility,
logging setup, artifact loading, and unit conversions.
"""

from __future__ import annotations

import random

import numpy as np


def set_random_seed(seed: int) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
