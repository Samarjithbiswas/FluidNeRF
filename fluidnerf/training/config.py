"""Training configuration for FluidNeRF.

Every field is consumed by ``trainer.py``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    # model
    pos_encoding_freqs: int = 10
    dir_encoding_freqs: int = 4
    hidden_dim: int = 256
    n_samples_coarse: int = 64

    # optimisation
    epochs: int = 2000
    batch_size_rays: int = 1024
    learning_rate: float = 5e-4
    scheduler_step: int = 500
    scheduler_gamma: float = 0.5

    # logging / hardware
    log_interval: int = 100
    device: str = "cpu"
