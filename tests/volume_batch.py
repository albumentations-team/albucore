"""Inputs for batched 3D geometry tests."""

import numpy as np
import torch


def volume_batch(dtype: type[np.uint8 | np.float32], channels: int, batch: int = 3) -> np.ndarray:
    """Build distinct non-cubic DHWC volumes to expose batch and axis mixing."""
    shape = (batch, 3, 4, 5, channels)
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    if dtype is np.uint8:
        return values.astype(np.uint8)
    return values / np.float32(10.0)


def tensor_batch(volumes: np.ndarray) -> torch.Tensor:
    """Convert NDHWC to an explicitly declared NCDHW Tensor view."""
    return torch.from_numpy(volumes).permute(0, 4, 1, 2, 3)
