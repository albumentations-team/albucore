"""C-order copies of channel-last NumPy views: mirrored and transposed pixels use block kernels."""

from __future__ import annotations

from typing import Any, TypeVar, cast

import cv2
import numpy as np

from albucore.utils import _LINUX_X86_64, _MACOS_ARM64

__all__ = ["c_order_copy"]

_ArrayT = TypeVar("_ArrayT", bound="np.ndarray[Any, Any]")

_OPENCV_DTYPES = frozenset(
    np.dtype(name)
    for name in ("bool", "uint8", "int8", "uint16", "int16", "uint32", "int32", "float16", "float32", "float64")
)
# Bytes per pixel (channels times item size) with specialized OpenCV kernels; `cv2.transpose` accepts only these.
_SPECIALIZED_PIXEL_BYTES = frozenset((1, 2, 3, 4, 6, 8, 12, 16, 24, 32))
# The generic `cv2.flip` loop also beats NumPy up to 16 bytes. Other contiguous mirrors use `np.take`.
_MIRROR_PIXEL_BYTES = _SPECIALIZED_PIXEL_BYTES | frozenset(range(1, 17))
# Below these element counts the kernel's per-call overhead exceeds NumPy's element-by-element copy.
_MIN_KERNEL_SIZE_ONE_CHANNEL = 32_768 if _LINUX_X86_64 else 6144
_MIN_KERNEL_SIZE = 2048 if _LINUX_X86_64 else 1024
# Three float32 channels: rotating a cropped view is faster as two flips than as `cv2.flip(..., -1)`.
_TWO_PASS_ROTATION_PIXEL_BYTES = 12
_PLANE_DIMENSIONS = 3
# Bytes in one NEON register.
_NEON_BYTES = 16


def c_order_copy(array: _ArrayT) -> _ArrayT:
    """Return a C-contiguous version of a `(H, W)` or `(..., H, W, C)` array, equal to `np.ascontiguousarray(array)`.

    Mirrored (`[:, ::-1]`, `[::-1, ::-1]`) and transposed (`swapaxes`, `rot90`) views, including flips and rotations of
    crops, are copied with block kernels; NumPy copies them element by element. Other views use NumPy's copy.

    Args:
        array: An array of any dtype. Other layouts are copied correctly but not accelerated.

    Returns:
        A C-contiguous array with the input shape, dtype and values. A C-contiguous input is returned as is.

    Examples:
        >>> c_order_copy(np.zeros((5, 7, 3), dtype=np.uint8)[:, ::-1]).flags.c_contiguous
        True
    """
    # A view that mirrors an axis of length one stays C-contiguous despite its negative stride.
    if array.flags.c_contiguous:
        return array
    copy = block_copy(array)
    return cast("_ArrayT", np.ascontiguousarray(array) if copy is None else copy)


def block_copy(array: np.ndarray) -> np.ndarray | None:
    """Copy mirrored or transposed pixels with a block kernel, or return None where NumPy's copy is the route."""
    one_channel = array.ndim < _PLANE_DIMENSIONS or array.shape[-1] == 1
    if array.size < (_MIN_KERNEL_SIZE_ONE_CHANNEL if one_channel else _MIN_KERNEL_SIZE):
        return None
    # Block kernels move whole pixels, so channels must be adjacent. This also rejects channel-first arrays early.
    if not one_channel and array.strides[-1] != array.itemsize:
        return None
    plane_steps = array.strides[-3:] if array.ndim >= _PLANE_DIMENSIONS else array.strides
    # Crops and row-reversed views step forward through pixels inside each row, where NumPy copies whole rows.
    row_wise = len(plane_steps) < 2 or 0 < plane_steps[1] <= abs(plane_steps[0])
    if row_wise or not (array.flags.aligned and array.dtype.isnative):
        return None
    if array.dtype == np.float16:
        # upstream: https://github.com/opencv/opencv/issues/31695, fixed by https://github.com/opencv/opencv/pull/31697
        # OpenCV flips float16 several times slower than the same bits as uint16 on Linux x86_64.
        copy = block_copy(array.view(np.uint16))
        return None if copy is None else copy.view(np.float16)

    pixels = array if array.ndim >= _PLANE_DIMENSIONS else array[..., None]
    pixel_bytes = pixels.shape[-1] * array.itemsize
    row_step, pixel_step = pixels.strides[-3:-1]
    if pixel_step == -pixel_bytes:
        copy = _mirrored_copy(pixels, rows_reversed=row_step < 0)
    elif abs(row_step) == pixel_bytes and pixel_bytes in _SPECIALIZED_PIXEL_BYTES and array.dtype in _OPENCV_DTYPES:
        copy = _transposed_copy(pixels)
    else:
        return None
    return None if copy is None else copy.reshape(array.shape)


def _plane_indices(pixels: np.ndarray) -> Any:
    # np.ndindex costs more than a small kernel, so a single image skips it.
    return ((),) if pixels.ndim == _PLANE_DIMENSIONS else np.ndindex(pixels.shape[:-3])


def _padded_rows(plane: np.ndarray) -> bool:
    """Whether OpenCV can read the forward `(..., H, W, C)` view: dense rows, possibly with a gap between them."""
    row_step = plane.strides[-3]
    return row_step >= plane.shape[-2] * plane.shape[-1] * plane.itemsize and row_step % plane.itemsize == 0


def _mirrored_copy(pixels: np.ndarray, *, rows_reversed: bool) -> np.ndarray | None:
    source = pixels[..., ::-1, ::-1, :] if rows_reversed else pixels[..., ::-1, :]
    height, width, channels = pixels.shape[-3:]
    pixel_bytes = channels * pixels.itemsize
    opencv = pixel_bytes in _MIRROR_PIXEL_BYTES and pixels.dtype in _OPENCV_DTYPES
    contiguous = source.flags.c_contiguous
    # A contiguous view mirrors in one call, as rows of W pixels, or of H * W pixels for a 180 degree rotation.
    row = height * width if rows_reversed else width
    # The generic `cv2.flip` loop is slow on those long rows.
    # On macOS ARM64 one long row is several times slower than a 2D rotation when its length leaves a SIMD tail.
    tail = _MACOS_ARM64 and rows_reversed and channels == 1 and height * width * pixels.itemsize % _NEON_BYTES
    if opencv and contiguous and not tail and (not rows_reversed or pixel_bytes in _SPECIALIZED_PIXEL_BYTES):
        return cast("np.ndarray", cv2.flip(source.reshape(-1, row, channels), 1))
    if opencv and _padded_rows(source):
        result = np.empty(pixels.shape, dtype=pixels.dtype)
        for index in _plane_indices(pixels):
            if rows_reversed and pixel_bytes == _TWO_PASS_ROTATION_PIXEL_BYTES:
                _plane_kernel(cv2.flip, source[index], result[index], 1)
                _plane_kernel(cv2.flip, result[index], result[index], 0)
            else:
                _plane_kernel(cv2.flip, source[index], result[index], -1 if rows_reversed else 1)
        return result
    # Without OpenCV, NumPy's own reversed copy wins for single 8-byte samples.
    if not contiguous or (not opencv and channels == 1):
        return None
    return np.take(source.reshape(-1, row, channels), np.arange(row - 1, -1, -1), axis=1)


def _plane_kernel(kernel: Any, source: np.ndarray, destination: np.ndarray, *args: int) -> None:
    # OpenCV reads `(H, W, 1)` as a single-channel image and needs a matching 2D destination.
    if source.shape[-1] == 1:
        source, destination = source[..., 0], destination[..., 0]
    kernel(source, *args, dst=destination)


def _transposed_copy(pixels: np.ndarray) -> np.ndarray | None:
    height, width, channels = pixels.shape[-3:]
    result = np.empty(pixels.shape, dtype=pixels.dtype)
    for index in _plane_indices(pixels):
        swapped = pixels[index].swapaxes(0, 1)
        rows_step, columns_step = (-1 if step < 0 else 1 for step in swapped.strides[:2])
        source = swapped[::rows_step, ::columns_step]
        if not _padded_rows(source):
            return None
        _plane_kernel(cv2.transpose, source, result[index])
        if rows_step < 0 or columns_step < 0:
            # Reversed source rows are reversed output columns, and the other way around.
            flip_code = -1 if rows_step == columns_step else int(rows_step < 0)
            plane = result[index].reshape(height, width, channels)
            _plane_kernel(cv2.flip, plane, plane, flip_code)
    return result
