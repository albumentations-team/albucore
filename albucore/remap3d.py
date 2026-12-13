"""Dense 3D resampling for NumPy and Torch volumes and batches."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import cv2
import numpy as np
import torch
import torch.nn.functional as torch_f

from albucore.sampling3d import (
    _GRID_SAMPLER_3D_OUT_SUPPORTED,
    _normalize_border_value,
    _sample3d_torch_cpu,
    _sample3d_torch_cpu_batch,
    _sample3d_torch_cpu_batch_preallocated_float32,
)
from albucore.tensor_bridge import numpy_to_tensor_layout, tensor_to_numpy_channel_last
from albucore.utils import _LINUX_X86_64

if TYPE_CHECKING:
    from albucore._types import ImageArrayT

__all__ = ["remap3d"]

_PREALLOCATED_BATCH_MIN_OUTPUT_ELEMENTS = 1_000_000
_MAX_EXACT_FLOAT32_INT = 16_777_216


def _sampling_grid_to_tensor(sampling_grid: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Share caller-owned NumPy grid storage with Torch or retain a Tensor grid directly."""
    if isinstance(sampling_grid, np.ndarray):
        return torch.from_numpy(sampling_grid)
    return sampling_grid


def _remap3d_numpy(
    volume: np.ndarray,
    sampling_grid: np.ndarray | torch.Tensor,
    interpolation: int,
    border_mode: int,
    border_values: np.ndarray,
) -> np.ndarray:
    """Bridge one ``DHWC`` NumPy volume through the shared CPU Torch sampler."""
    tensor = numpy_to_tensor_layout(volume, "CDHW")
    result = _sample3d_torch_cpu(
        tensor,
        _sampling_grid_to_tensor(sampling_grid),
        interpolation,
        border_mode,
        border_values,
    )
    return tensor_to_numpy_channel_last(result, "CDHW")


def _remap3d_numpy_batch(
    volumes: np.ndarray,
    sampling_grid: np.ndarray | torch.Tensor,
    interpolation: int,
    border_mode: int,
    border_values: np.ndarray,
) -> np.ndarray:
    """Bridge one ``NDHWC`` NumPy batch through the shared CPU Torch sampler."""
    tensor = numpy_to_tensor_layout(volumes, "NCDHW")
    result = _remap3d_torch_cpu_batch(
        tensor,
        _sampling_grid_to_tensor(sampling_grid),
        interpolation,
        border_mode,
        border_values,
    )
    return tensor_to_numpy_channel_last(result, "NCDHW")


def _remap3d_nearest_replicate_index_select(
    volumes: torch.Tensor,
    sampling_grid: torch.Tensor,
) -> torch.Tensor | None:
    """Sample one float32 index ramp and gather across contiguous NCDHW planes."""
    batch_size, channels, depth, height, width = volumes.shape
    planes = batch_size * channels
    min_planes = 2 if _LINUX_X86_64 else (16 if volumes.dtype == torch.float16 else 4)
    if planes < min_planes or not volumes.is_contiguous() or sampling_grid.dtype != torch.float32:
        return None
    dhw = depth * height * width
    out_d, out_h, out_w = sampling_grid.shape[:3]
    if dhw <= 0 or dhw > _MAX_EXACT_FLOAT32_INT or out_d <= 0 or out_h <= 0 or out_w <= 0:
        return None
    with torch.no_grad():
        ramp = torch.arange(dhw, dtype=torch.float32).reshape(1, 1, depth, height, width)
        indices = torch_f.grid_sample(
            ramp,
            sampling_grid.unsqueeze(0),
            mode="nearest",
            padding_mode="border",
            align_corners=False,
        )
        gathered = torch.index_select(volumes.reshape(planes, dhw), 1, indices.reshape(-1).to(torch.int32))
        return gathered.reshape(batch_size, channels, out_d, out_h, out_w)


def _remap3d_torch_cpu_batch(
    volumes: torch.Tensor,
    sampling_grid: torch.Tensor,
    interpolation: int,
    border_mode: int,
    border_values: np.ndarray,
) -> torch.Tensor:
    """Sample wide prevalidated batches independently while sharing grid and fill preparation."""
    if interpolation == cv2.INTER_NEAREST and border_mode == cv2.BORDER_REPLICATE:
        indexed = _remap3d_nearest_replicate_index_select(volumes, sampling_grid)
        if indexed is not None:
            return indexed
    if volumes.shape[0] >= 4 and volumes.shape[1] > 1:
        output_elements = (
            volumes.shape[0]
            * volumes.shape[1]
            * sampling_grid.shape[0]
            * sampling_grid.shape[1]
            * sampling_grid.shape[2]
        )
        use_preallocated_output = (
            _LINUX_X86_64
            and _GRID_SAMPLER_3D_OUT_SUPPORTED
            and volumes.dtype == torch.float32
            and volumes.is_contiguous()
            and output_elements >= _PREALLOCATED_BATCH_MIN_OUTPUT_ELEMENTS
            and (
                interpolation == cv2.INTER_NEAREST
                or (interpolation == cv2.INTER_LINEAR and border_mode == cv2.BORDER_CONSTANT and np.any(border_values))
            )
        )
        if use_preallocated_output:
            return _sample3d_torch_cpu_batch_preallocated_float32(
                volumes,
                sampling_grid,
                interpolation,
                border_mode,
                border_values,
            )
        # A native grid_sample batch is slower for these remap workloads.
        return torch.stack(
            [
                _sample3d_torch_cpu(volume, sampling_grid, interpolation, border_mode, border_values)
                for volume in volumes
            ],
        )
    return _sample3d_torch_cpu_batch(volumes, sampling_grid, interpolation, border_mode, border_values)


@overload
def remap3d(
    volume: ImageArrayT,
    sampling_grid: np.ndarray | torch.Tensor,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
) -> ImageArrayT: ...


@overload
def remap3d(
    volume: torch.Tensor,
    sampling_grid: np.ndarray | torch.Tensor,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
) -> torch.Tensor: ...


def remap3d(
    volume: np.ndarray | torch.Tensor,
    sampling_grid: np.ndarray | torch.Tensor,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
) -> np.ndarray | torch.Tensor:
    """Apply one normalized dense pull grid to a NumPy or CPU Tensor volume or batch.

    A single NumPy volume uses ``(D, H, W, C)`` and a batch uses ``(N, D, H, W, C)``.
    A single CPU Tensor uses ``(C, D, H, W)`` and a batch uses ``(N, C, D, H, W)``.
    ``sampling_grid`` has ``(D_out, H_out, W_out, 3)`` layout, contains normalized
    ``align_corners=False`` coordinates in ``(x, y, z)`` order, and may be a NumPy
    array or CPU Torch tensor. Its spatial shape defines the output. One grid is shared
    by every volume. Supported volume dtypes are ``uint8``, ``float16``, and ``float32``. Callers
    validate the volume, grid, and parameter contract before this low-level kernel.
    This primitive does not inspect the dense grid for identity.

    Args:
        volume: NumPy ``DHWC``/``NDHWC`` array or CPU Torch ``CDHW``/``NCDHW`` tensor.
        sampling_grid: Float32 normalized pull grid with shape ``(D_out, H_out, W_out, 3)``.
        interpolation: ``cv2.INTER_LINEAR`` for trilinear sampling or ``cv2.INTER_NEAREST``.
        border_mode: ``cv2.BORDER_CONSTANT`` or ``cv2.BORDER_REPLICATE``.
        border_value: Constant scalar or one value per channel, shared by the batch.

    Returns:
        A newly sampled volume or batch with the input container, dtype, layout, and channels.
    """
    if isinstance(volume, np.ndarray):
        channels = volume.shape[-1]
        if volume.ndim == 5:
            output_size = tuple(sampling_grid.shape[:3])
            if volume.shape[0] == 0:
                return np.empty((0, *output_size, channels), dtype=volume.dtype)
            border_values = _normalize_border_value(border_value, channels)
            return _remap3d_numpy_batch(volume, sampling_grid, interpolation, border_mode, border_values)
        border_values = _normalize_border_value(border_value, channels)
        return _remap3d_numpy(volume, sampling_grid, interpolation, border_mode, border_values)

    if volume.ndim == 5:
        output_size = tuple(sampling_grid.shape[:3])
        channels = volume.shape[1]
        if volume.shape[0] == 0:
            return volume.new_empty((0, channels, *output_size))
        border_values = _normalize_border_value(border_value, channels)
        return _remap3d_torch_cpu_batch(
            volume,
            _sampling_grid_to_tensor(sampling_grid),
            interpolation,
            border_mode,
            border_values,
        )

    channels = volume.shape[0]
    border_values = _normalize_border_value(border_value, channels)
    return _sample3d_torch_cpu(
        volume,
        _sampling_grid_to_tensor(sampling_grid),
        interpolation,
        border_mode,
        border_values,
    )
