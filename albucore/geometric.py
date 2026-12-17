"""Geometric operations with multi-channel support.

Drop-in for cv2.warpAffine, cv2.warpPerspective, cv2.copyMakeBorder, cv2.remap.
Chunking when OpenCV limits apply. blur, GaussianBlur, medianBlur, resize, filter2D
accept more than 4 channels, but only up to ``get_opencv_max_channels()``.
OpenCV channel limits: see ``benchmarks/README.md``.
"""

from collections.abc import Callable
from typing import cast, overload

import cv2
import numpy as np
import torch
import torch.nn.functional as torch_f
from numpy.typing import NDArray

from albucore._float_cast import _cast_float_numpy
from albucore._types import ArrayT, TensorImageLayout
from albucore.affine3d import warp_affine3d
from albucore.filter3d import gaussian_blur3d
from albucore.pad3d import pad3d
from albucore.remap3d import remap3d
from albucore.tensor_bridge import (
    dispatch_tensor_image,
    numpy_to_tensor_layout,
    tensor_operand_to_numpy,
    tensor_to_numpy_channel_last,
)
from albucore.utils import (
    _ARM64,
    _LINUX_X86_64,
    _MACOS_ARM64,
    _MAX_OPENCV_CHANNELS,
    MAX_OPENCV_WORKING_CHANNELS,
    get_num_channels,
    maybe_process_in_chunks,
)

# Interpolations that require chunking for >4ch (CI: _src.channels() <= 4)
# upstream: opencv/opencv#26962 (open; PR #30652 open): drop CUBIC/LANCZOS4 once a release ships #30652;
# INTER_LINEAR_EXACT stays (opencv/opencv#26961 closed, warps documented as unsupported).
_INTERP_NEEDS_CHUNK = {cv2.INTER_CUBIC, cv2.INTER_LANCZOS4, cv2.INTER_LINEAR_EXACT}
# Single-channel nearest H/W shrink with a depth change: the per-slice OpenCV route is faster for smaller volumes.
_RESIZE3D_NEAREST_TAKE_SINGLE_CHANNEL_MIN_ELEMENTS = 1_048_576
# Float nearest all-axis upscale: OpenCV packs D*C channels and slows down above this count.
_RESIZE3D_NEAREST_TAKE_FLOAT_UPSCALE_PACKED_CHANNELS = 128
# Source indices travel through a float32 ramp, which is exact only up to 2**24.
_RESIZE3D_NEAREST_TAKE_MAX_AXIS = 1 << 24
_RESIZE3D_DEPTH_ONE_MIN_ELEMENTS = 4_096
# cv2.remap accepts destination sides below SHRT_MAX only.
_MAX_REMAP_DST_SIDE = 32_766
# remap does not support INTER_LINEAR_EXACT; only CUBIC/LANCZOS4 need chunking
# upstream: opencv/opencv#26962 (open; PR #30652 open): remove when a release ships #30652 (remap above 4 channels).
_REMAP_INTERP_NEEDS_CHUNK = {cv2.INTER_CUBIC, cv2.INTER_LANCZOS4}
_RESIZE_TENSOR_FLOAT16_LINEAR_MIN_ELEMENTS = 16_384
_RESIZE_TENSOR_FLOAT16_NEAREST_MIN_ELEMENTS = 61_440
_LINUX_FLOAT16_TENSOR_PAD_MAX_ELEMENTS = 3_686_400

__all__ = [
    "copy_make_border",
    "flip_volume",
    "gaussian_blur3d",
    "pad3d",
    "remap",
    "remap3d",
    "resize",
    "resize3d",
    "rot90_volume",
    "transpose_volume",
    "warp_affine",
    "warp_affine3d",
    "warp_perspective",
]


@overload
def flip_volume(
    volume: ArrayT,
    axes: int | tuple[int, ...],
) -> ArrayT: ...


@overload
def flip_volume(
    volume: torch.Tensor,
    axes: int | tuple[int, ...],
) -> torch.Tensor: ...


def flip_volume(
    volume: np.ndarray | torch.Tensor,
    axes: int | tuple[int, ...],
) -> np.ndarray | torch.Tensor:
    """Flip one or more axes in a prevalidated volume.

    NumPy volumes use ``(D, H, W, C)`` layout and CPU Tensors use ``(C, D, H, W)``.

    Args:
        volume: Prevalidated uint8, float16, or float32 NumPy ``DHWC`` volume or CPU Torch ``CDHW`` tensor.
        axes: Axis or axes in the supplied container's native layout.

    Returns:
        A flipped volume with the same container, layout, shape, and dtype, preserving the selected backend's native
        stride semantics.

    The caller validates container, layout, dtype, device, strides, and autograd state before entering Albucore.
    """
    if isinstance(volume, np.ndarray):
        return np.flip(volume, axis=axes)
    if volume.dtype == torch.float16 and volume.is_contiguous():
        dims = (axes,) if isinstance(axes, int) else axes
        # upstream: pytorch/pytorch#209551 (open): remove when native float16 flip ties int16.
        return torch.flip(volume.view(torch.int16), dims=dims).view(torch.float16)
    return torch.flip(volume, dims=(axes,) if isinstance(axes, int) else axes)


@overload
def transpose_volume(volume: ArrayT, axis1: int, axis2: int) -> ArrayT: ...


@overload
def transpose_volume(volume: torch.Tensor, axis1: int, axis2: int) -> torch.Tensor: ...


def transpose_volume(volume: np.ndarray | torch.Tensor, axis1: int, axis2: int) -> np.ndarray | torch.Tensor:
    """Transpose two axes in a prevalidated volume.

    NumPy volumes use ``(D, H, W, C)`` layout and CPU Tensors use ``(C, D, H, W)``.

    Args:
        volume: Prevalidated uint8, float16, or float32 NumPy ``DHWC`` volume or CPU Torch ``CDHW`` tensor.
        axis1: First axis in the supplied container's native layout.
        axis2: Second axis in the supplied container's native layout.

    Returns:
        A transposed volume with the same container and dtype, preserving the selected backend's native stride
        semantics.

    The caller validates container, layout, dtype, device, strides, and autograd state before entering Albucore.
    """
    if isinstance(volume, np.ndarray):
        return np.swapaxes(volume, axis1, axis2)
    return volume.transpose(axis1, axis2)


@overload
def rot90_volume(
    volume: ArrayT,
    k: int,
    axes: tuple[int, int],
) -> ArrayT: ...


@overload
def rot90_volume(
    volume: torch.Tensor,
    k: int,
    axes: tuple[int, int],
) -> torch.Tensor: ...


def rot90_volume(
    volume: np.ndarray | torch.Tensor,
    k: int,
    axes: tuple[int, int],
) -> np.ndarray | torch.Tensor:
    """Rotate a prevalidated volume counterclockwise in one ordered axis plane.

    NumPy volumes use ``(D, H, W, C)`` layout and CPU Tensors use ``(C, D, H, W)``.

    Args:
        volume: Prevalidated uint8, float16, or float32 NumPy ``DHWC`` volume or CPU Torch ``CDHW`` tensor.
        k: Number of counterclockwise 90-degree turns.
        axes: Ordered axis pair in the supplied container's native layout.

    Returns:
        A rotated volume with the same container and dtype, preserving the selected backend's native stride semantics.

    The caller validates container, layout, dtype, device, strides, autograd state, k, and axes before entering
    Albucore.
    """
    if isinstance(volume, np.ndarray):
        return np.rot90(volume, k, axes=axes)
    if volume.dtype == torch.float16 and volume.is_contiguous():
        # upstream: pytorch/pytorch#209551 (open): remove when native float16 flip, which rot90 reduces to, ties int16.
        return torch.rot90(volume.view(torch.int16), k, dims=axes).view(torch.float16)
    return torch.rot90(volume, k, dims=axes)


# upstream: opencv/opencv#22283 (open; PR #30658 open): when #30658 ships, remove only the `None` return for per-channel
# values above 4; keep the normalization.
def _border_value_for_cv2(
    value: object,
) -> float | tuple[float, ...] | None:
    """Convert border/value to cv2-compatible format (max 4 elements).

    OpenCV's warpAffine, warpPerspective, and copyMakeBorder accept at most 4 values
    for borderValue (one per channel, BGR + alpha). This helper normalizes user input:

    - Scalar or int: broadcast to (v, v, v, v)
    - len <= 4: pass through (possibly as scalar if len 1)
    - len > 4 uniform (all same): (v,)*4
    - len > 4 per-channel (different values): return None — caller must use chunked path

    Returns:
        cv2-compatible value, or None if per-channel len>4 (needs chunking).
    """
    if np.isscalar(value):
        return (float(cast("float", value)),) * 4
    if isinstance(value, np.ndarray):
        values_flat = value.flatten()
        if len(values_flat) <= 4:
            return tuple(values_flat.tolist()) if len(values_flat) > 1 else float(values_flat[0])
        if np.all(values_flat == values_flat[0]):
            return (float(values_flat[0]),) * 4
        return None  # per-channel len>4, needs chunking
    if isinstance(value, (tuple, list)):
        if len(value) <= 4:
            return tuple(value) if len(value) > 1 else value[0]
        if all(elem == value[0] for elem in value):
            return (value[0],) * 4
        return None
    return None


# upstream: opencv/opencv#22283 (PR #30658 open): only its `None` result goes away with #30658; keep the
# transparent-border short-circuit.
def _border_value_for_chunks(value: object, border_mode: int) -> float | tuple[float, ...] | None:
    """Like ``_border_value_for_cv2``, but transparent borders never read the value, so they never split channels."""
    if value is None or border_mode == cv2.BORDER_TRANSPARENT:
        return 0
    return _border_value_for_cv2(value)


# upstream: opencv/opencv#22283 (open; PR #30658 open): remove the per-channel borderValue chunking when #30658 ships;
# keep chunking above _MAX_OPENCV_CHANNELS.
def _apply_in_chunks(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    channel_values: np.ndarray,
    fn: Callable[
        [NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], tuple[float, ...]],
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    ],
    dst: np.ndarray | None = None,
) -> np.ndarray:
    """Apply fn(chunk, border_value) over groups of ≤4 channels.

    The 2-channel remainder is processed as individual 1-channel slices because
    cv2 can fail on 2-channel inputs for some operations.

    Args:
        img: (H, W, C) image. uint8, float16, or float32.
        channel_values: Per-channel border values, shape (C,).
        fn: Function taking (chunk, border_value_tuple) → warped chunk.
        dst: Optional pre-allocated output array. Allocated on first chunk if None.

    Returns:
        Output image (H_out, W_out, C).
    """
    num_channels = img.shape[-1]
    result: np.ndarray | None = dst
    offset = 0

    def apply(chunk: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], bv: tuple[float, ...]) -> None:
        nonlocal result, offset
        out = np.atleast_3d(fn(chunk, bv))
        if result is None:
            result = np.empty((*out.shape[:2], num_channels), dtype=img.dtype)
        chunk_size = out.shape[-1]
        result[:, :, offset : offset + chunk_size] = out
        offset += chunk_size

    for i in range(0, num_channels, 4):
        if num_channels - i == 2:
            for j in range(2):
                apply(img[:, :, i + j : i + j + 1], (float(channel_values[i + j]),) * 4)
        else:
            apply(img[:, :, i : min(i + 4, num_channels)], tuple(channel_values[i : i + 4].tolist()))

    return cast("np.ndarray", result)


# upstream: opencv/opencv#22283 (open; PR #30658 open): remove the per-channel borderValue chunking when #30658 ships;
# keep chunking above _MAX_OPENCV_CHANNELS.
def _warp_affine_chunked(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    m: np.ndarray,
    dsize: tuple[int, int],
    flags: int,
    border_mode: int,
    border_value: float | tuple[float, ...] | np.ndarray,
    dst: np.ndarray | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Chunk warpAffine when per-channel border_value has len > 4."""
    channel_values = np.array(border_value, dtype=np.float64).flatten()
    return _apply_in_chunks(
        img,
        channel_values,
        lambda chunk, bv: cast(
            "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
            cv2.warpAffine(chunk, m, dsize, flags=flags, borderMode=border_mode, borderValue=bv),
        ),
        dst=dst,
    )


def _convert_border_values(values: object, dtype: np.dtype) -> np.ndarray:
    """Convert per-channel border values to the image dtype the way OpenCV does."""
    channel_values = np.asarray(values, dtype=np.float64).reshape(-1)
    if np.issubdtype(dtype, np.integer):
        limits = np.iinfo(dtype)
        rounded = np.rint(channel_values)
        # float64 rounds the int64 and uint64 maxima up, so the clipped value can still be out of range.
        with np.errstate(invalid="ignore"):
            converted = np.clip(rounded, limits.min, limits.max).astype(dtype)
        converted[rounded >= limits.max] = limits.max
        return converted
    # OpenCV converts the double value to float32 first, so float16 rounds twice.
    with np.errstate(over="ignore"):
        return channel_values.astype(np.float32).astype(dtype)


# upstream: opencv/opencv#30459 (open; PR #30470 open; perspective half: PR #31527 merged 2026-12-11, unreleased on
# main): remove when a release ships both.
def _warp_nearest_view_dtype(dtype: np.dtype, channels: int) -> np.dtype | None:
    """Return the dtype whose 1, 3 or 4 channel view holds one whole pixel, if any.

    OpenCV warps those channel counts with one coordinate rule (float32 coordinates, half to even) and other counts
    with a fixed-point rule that picks different pixels.
    """
    if channels in (1, 3, 4):
        return dtype
    pixel_bytes = channels * dtype.itemsize
    if pixel_bytes in (2, 6, 8):
        return np.dtype(np.uint16)
    if pixel_bytes == 4:
        return np.dtype(np.uint8)
    return None


# upstream: opencv/opencv#30459 (open; PR #30470 open; perspective half: PR #31527 merged 2026-12-11, unreleased on
# main): remove when a release ships both.
def _warp_nearest_kernel(
    perspective: bool,
    src: np.ndarray,
    matrix: np.ndarray,
    dsize: tuple[int, int],
    flags: int,
    border_mode: int,
    border_value: list[float],
    dst: np.ndarray,
) -> None:
    """Write one nearest warp of a 1, 3 or 4 channel image into ``dst``."""
    warp = cv2.warpPerspective if perspective else cv2.warpAffine
    options = {"flags": flags, "borderMode": border_mode, "borderValue": border_value}
    if perspective and _ARM64 and src.dtype == np.uint8 and src.shape[-1] == 1:
        # The ARM HAL kernel for this type picks other pixels; uint16 uses OpenCV's kernel and is faster.
        wide = dst.astype(np.uint16)
        warp(src.astype(np.uint16), matrix, dsize, dst=wide, **options)
        np.copyto(dst, wide, casting="unsafe")
        return
    # upstream: opencv/opencv#30967 (merged 2026-11-20, unreleased on main after 5.1.0): remove the IPP toggle in the
    # first release after 5.1.0 that contains #30967 (fixes #30966).
    if (
        perspective
        and src.dtype == np.float32
        and src.shape[-1] == 1
        and border_mode in (cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE)
        and cv2.ipp.useIPP()
    ):
        # OpenCV 5.1 stores this flag in thread-local storage.
        cv2.ipp.setUseIPP(False)
        try:
            warp(src, matrix, dsize, dst=dst, **options)
        finally:
            cv2.ipp.setUseIPP(True)
        return
    warp(src, matrix, dsize, dst=dst, **options)


def _warp_nearest_into(
    perspective: bool,
    src: np.ndarray,
    matrix: np.ndarray,
    dsize: tuple[int, int],
    flags: int,
    border_mode: int,
    fill: np.ndarray,
    dst: np.ndarray,
) -> None:
    channels = src.shape[-1]
    view_dtype = _warp_nearest_view_dtype(src.dtype, channels)
    if view_dtype is not None:
        _warp_nearest_kernel(
            perspective,
            src.view(view_dtype),
            matrix,
            dsize,
            flags,
            border_mode,
            fill.view(view_dtype).tolist(),
            dst.view(view_dtype),
        )
        return

    # Warp the source coordinates themselves, then gather every channel with one integer-map remap.
    # One int32 per pixel holds (x, y) as two int16 values on the little-endian platforms OpenCV wheels support.
    height, width = src.shape[:2]
    packed = np.arange(height, dtype=np.int32)[:, None] << 16 | np.arange(width, dtype=np.int32)
    grid = packed.view(np.int16).reshape(height, width, 2)
    # -1 marks destination pixels that fall outside the source.
    outside = np.full(2, -1, dtype=np.int16)
    fixed_map = np.empty((*dst.shape[:2], 2), dtype=np.int16)
    if border_mode == cv2.BORDER_TRANSPARENT:
        fixed_map.fill(-1)
    _warp_nearest_into(perspective, grid, matrix, dsize, flags, border_mode, outside, fixed_map)
    gather_border = cv2.BORDER_TRANSPARENT if border_mode == cv2.BORDER_TRANSPARENT else cv2.BORDER_CONSTANT
    # remap snapshots a shared source per call, so an earlier tile could overwrite pixels a later one reads.
    if max(dst.shape[:2]) > _MAX_REMAP_DST_SIDE and np.may_share_memory(src, dst):
        src = src.copy()
    for top in range(0, dst.shape[0], _MAX_REMAP_DST_SIDE):
        for left in range(0, dst.shape[1], _MAX_REMAP_DST_SIDE):
            window = np.s_[top : top + _MAX_REMAP_DST_SIDE, left : left + _MAX_REMAP_DST_SIDE]
            remap(
                src,
                fixed_map[window],
                cast("np.ndarray", None),  # a CV_16SC2 map needs no second map
                cv2.INTER_NEAREST,
                gather_border,
                fill,
                dst=dst[window],
            )


def _warp_nearest_fill(
    border_value: float | tuple[float, ...] | np.ndarray | None,
    channels: int,
    dtype: np.dtype,
) -> np.ndarray:
    """Expand a border value to one value per channel in the image dtype."""
    if border_value is None:
        return np.zeros(channels, dtype=dtype)
    value = _border_value_for_cv2(border_value)
    # OpenCV pads a short value to four with zeros and repeats those four; longer vectors are per channel.
    values = (
        np.ravel(border_value)[:channels] if value is None else np.resize((*np.ravel(value), 0, 0, 0)[:4], channels)
    )
    return _convert_border_values(values, dtype)


def _warp_nearest(
    perspective: bool,
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    matrix: np.ndarray,
    dsize: tuple[int, int],
    flags: int,
    border_mode: int,
    border_value: float | tuple[float, ...] | np.ndarray | None,
    dst: np.ndarray | None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Nearest warp that picks the same source pixels for every channel count and dtype."""
    if dsize[0] <= 0 or dsize[1] <= 0:
        dsize = (img.shape[1], img.shape[0])
    channels = img.shape[-1]
    fill = _warp_nearest_fill(border_value, channels, img.dtype)
    result = np.empty((dsize[1], dsize[0], channels), dtype=img.dtype) if dst is None else dst
    # Pixel views need adjacent channels, and OpenCV also needs adjacent pixels in its output.
    source = img if img.strides[-1] == img.itemsize else np.ascontiguousarray(img)
    dense = result.strides[1:] == (channels * result.itemsize, result.itemsize)
    if dense:
        target = result
    elif border_mode == cv2.BORDER_TRANSPARENT:
        target = np.ascontiguousarray(result)
    else:
        target = np.empty_like(result, order="C")
    if img.dtype == np.float16:
        _warp_nearest_into(
            perspective,
            source.view(np.uint16),
            matrix,
            dsize,
            flags,
            border_mode,
            fill.view(np.uint16),
            target.view(np.uint16),
        )
    else:
        _warp_nearest_into(perspective, source, matrix, dsize, flags, border_mode, fill, target)
    if target is not result:
        np.copyto(result, target)
    return result


def _float16_nearest_integer_source(img: NDArray[np.float16]) -> np.ndarray | None:
    channels = img.shape[-1]
    if channels == 2 or (channels == 9 and channels * 2 <= _MAX_OPENCV_CHANNELS):
        return img.view(np.uint8).reshape(*img.shape[:2], channels * 2)
    if channels in (1, 3) and channels <= _MAX_OPENCV_CHANNELS:
        return img.view(np.uint16)
    return None


def _warp_affine_float16(
    img: NDArray[np.float16],
    m: np.ndarray,
    dsize: tuple[int, int],
    flags: int,
    border_mode: int,
    border_value: float | tuple[float, ...] | np.ndarray | None,
    dst: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    wide_result = warp_affine(_cast_float_numpy(img, np.float32), m, dsize, flags, border_mode, border_value)
    return _cast_float_numpy(wide_result, np.float16, out=cast("NDArray[np.float16] | None", dst))


@overload
def warp_affine(
    img: ArrayT,
    m: np.ndarray,
    dsize: tuple[int, int],
    flags: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: ArrayT | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> ArrayT: ...


@overload
def warp_affine(
    img: torch.Tensor,
    m: np.ndarray,
    dsize: tuple[int, int],
    flags: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> torch.Tensor: ...


def warp_affine(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor,
    m: np.ndarray,
    dsize: tuple[int, int],
    flags: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor:
    """Affine warp. Drop-in for cv2.warpAffine with multi-channel support.

    Accepts 2x3 or 3x3 affine matrix (3x3 uses first two rows).

    Nearest warps pick the same source pixels for every channel count and dtype: float32 coordinates rounded half to
    even, as nearest ``remap`` does. OpenCV applies that rule to 1, 3 and 4 channel images only, so other pixel sizes
    are warped through such a view or, where none exists, through a warped coordinate grid.
    On x86 builds with IPP, affine warps with constant or replicate borders round ties up instead, again for every
    channel count and dtype; IPP is kept there because it is up to twice as fast.

    For other interpolations OpenCV warpAffine accepts >4 channels up to its encoded channel limit when:
    - Interpolation is INTER_LINEAR or INTER_AREA
    - border_value is scalar or len <= 4

    We chunk when:
    - C exceeds OpenCV's encoded channel limit
    - C > 4 AND (flags in {INTER_CUBIC, INTER_LANCZOS4, INTER_LINEAR_EXACT} OR border_value_cv2 is None)
    - border_value_cv2 is None: per-channel border_value len>4 → _warp_affine_chunked
    - border_value_cv2 is not None: uniform border_value → maybe_process_in_chunks

    Float16 nearest warps copy pixels through integer views; other float16 interpolations use the float32 path.

    Args:
        img: (H, W, C) image. uint8, float16, or float32.
        m: 2x3 or 3x3 affine matrix (3x3 uses first two rows).
        dsize: (width, height) output size.
        flags: Interpolation flags (cv2.INTER_*).
        border_mode: Border mode (cv2.BORDER_*).
        border_value: Scalar, tuple, or array. Per-channel len>4 triggers chunking.
        dst: Optional pre-allocated output array.
        layout: Required for Tensor input; selects CHW or NCHW.

    Returns:
        Warped image, shape (dsize[1], dsize[0], C).
    """
    if isinstance(img, torch.Tensor):
        matrix = tensor_operand_to_numpy(m, layout)
        dst_view = tensor_to_numpy_channel_last(dst, layout) if isinstance(dst, torch.Tensor) else dst
        result = dispatch_tensor_image(
            img,
            layout,
            warp_affine,
            matrix,
            dsize,
            flags,
            border_mode,
            border_value,
            dst=dst_view,
        )
        return dst if isinstance(dst, torch.Tensor) else result

    dst = cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None", dst)
    nearest = flags & cv2.INTER_MAX == cv2.INTER_NEAREST

    if img.dtype == np.float16 and not nearest:
        return _warp_affine_float16(cast("NDArray[np.float16]", img), m, dsize, flags, border_mode, border_value, dst)

    m = np.asarray(m[:2, :], dtype=np.float32)
    if nearest:
        return _warp_nearest(False, img, m, dsize, flags, border_mode, border_value, dst)
    num_channels = get_num_channels(img)
    if num_channels == 1 and dst is None and dsize[0] > 0 and dsize[1] > 0:
        dst = np.empty((dsize[1], dsize[0], num_channels), dtype=img.dtype)
    border_value_cv2 = _border_value_for_chunks(border_value, border_mode)

    needs_chunk = num_channels > MAX_OPENCV_WORKING_CHANNELS and (
        num_channels > _MAX_OPENCV_CHANNELS or flags in _INTERP_NEEDS_CHUNK or border_value_cv2 is None
    )
    if needs_chunk:
        if border_value_cv2 is None and border_value is not None:
            return _warp_affine_chunked(img, m, dsize, flags, border_mode, border_value, dst=dst)
        return maybe_process_in_chunks(
            cv2.warpAffine,
            M=m,
            dsize=dsize,
            flags=flags,
            borderMode=border_mode,
            borderValue=border_value_cv2,
            dst=dst,
        )(img)

    return cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
        cv2.warpAffine(
            img,
            m,
            dsize,
            flags=flags,
            borderMode=border_mode,
            borderValue=border_value_cv2 or 0,
            dst=dst,
        ),
    )


def _warp_perspective_chunked(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    m: np.ndarray,
    dsize: tuple[int, int],
    flags: int,
    border_mode: int,
    border_value: float | tuple[float, ...] | np.ndarray,
    dst: np.ndarray | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Chunk warpPerspective when per-channel border_value has len > 4."""
    channel_values = np.array(border_value, dtype=np.float64).flatten()
    return _apply_in_chunks(
        img,
        channel_values,
        lambda chunk, bv: cast(
            "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
            cv2.warpPerspective(chunk, m, dsize, flags=flags, borderMode=border_mode, borderValue=bv),
        ),
        dst=dst,
    )


@overload
def warp_perspective(
    img: ArrayT,
    m: np.ndarray,
    dsize: tuple[int, int],
    flags: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: ArrayT | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> ArrayT: ...


@overload
def warp_perspective(
    img: torch.Tensor,
    m: np.ndarray,
    dsize: tuple[int, int],
    flags: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> torch.Tensor: ...


def warp_perspective(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor,
    m: np.ndarray,
    dsize: tuple[int, int],
    flags: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor:
    """Perspective warp. Drop-in for cv2.warpPerspective with multi-channel support.

    Nearest warps pick the same source pixels for every channel count and dtype; see ``warp_affine``.

    For other interpolations OpenCV warpPerspective accepts >4 channels up to its encoded channel limit when:
    - Interpolation is INTER_LINEAR or INTER_AREA
    - border_value is scalar or len <= 4

    We chunk when:
    - C exceeds OpenCV's encoded channel limit
    - C > 4 AND (flags in {INTER_CUBIC, INTER_LANCZOS4, INTER_LINEAR_EXACT} OR border_value_cv2 is None)
    - border_value_cv2 is None: per-channel border_value len>4 → _warp_perspective_chunked
    - border_value_cv2 is not None: uniform border_value → maybe_process_in_chunks

    Float16 nearest warps copy pixels through integer views; other float16 interpolations use the float32 path.

    Args:
        img: (H, W, C) image. uint8, float16, or float32.
        m: 3x3 perspective matrix.
        dsize: (width, height) output size.
        flags: Interpolation flags.
        border_mode: Border mode.
        border_value: Scalar, tuple, or array. Per-channel len>4 → chunked path.
        dst: Optional pre-allocated output array.
        layout: Required for Tensor input; selects CHW or NCHW.

    Returns:
        Warped image, shape (dsize[1], dsize[0], C).
    """
    result: np.ndarray | torch.Tensor
    if isinstance(img, torch.Tensor):
        matrix = tensor_operand_to_numpy(m, layout)
        dst_view = tensor_to_numpy_channel_last(dst, layout) if isinstance(dst, torch.Tensor) else dst
        result = dispatch_tensor_image(
            img,
            layout,
            warp_perspective,
            matrix,
            dsize,
            flags,
            border_mode,
            border_value,
            dst=dst_view,
        )
        return dst if isinstance(dst, torch.Tensor) else result

    dst = cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None", dst)

    if flags & cv2.INTER_MAX == cv2.INTER_NEAREST:
        return _warp_nearest(True, img, m, dsize, flags, border_mode, border_value, dst)

    if img.dtype == np.float16:
        wide_result = warp_perspective(
            _cast_float_numpy(img, np.float32),
            m,
            dsize,
            flags,
            border_mode,
            border_value,
        )
        return _cast_float_numpy(wide_result, np.float16, out=cast("NDArray[np.float16] | None", dst))

    if img.shape[-1] == 1 and dst is None and dsize[0] > 0 and dsize[1] > 0:
        dst = np.empty((dsize[1], dsize[0], 1), dtype=img.dtype)

    num_channels = get_num_channels(img)
    border_value_cv2 = _border_value_for_chunks(border_value, border_mode)

    needs_chunk = num_channels > MAX_OPENCV_WORKING_CHANNELS and (
        num_channels > _MAX_OPENCV_CHANNELS or flags in _INTERP_NEEDS_CHUNK or border_value_cv2 is None
    )
    if needs_chunk:
        if border_value_cv2 is None and border_value is not None:
            return _warp_perspective_chunked(img, m, dsize, flags, border_mode, border_value, dst=dst)
        return maybe_process_in_chunks(
            cv2.warpPerspective,
            M=m,
            dsize=dsize,
            flags=flags,
            borderMode=border_mode,
            borderValue=border_value_cv2,
            dst=dst,
        )(img)

    return cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
        cv2.warpPerspective(
            img,
            m,
            dsize,
            flags=flags,
            borderMode=border_mode,
            borderValue=border_value_cv2 or 0,
            dst=dst,
        ),
    )


def _copy_make_border_constant_channels(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    top: int,
    bottom: int,
    left: int,
    right: int,
    value: float | tuple[float, ...] | np.ndarray,
    *,
    dst: np.ndarray | None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Fill per-channel constant borders with NumPy, matching OpenCV's value conversion."""
    fill = _convert_border_values(value, img.dtype)
    height, width = img.shape[:2]
    shape = (height + top + bottom, width + left + right, img.shape[-1])
    result = np.empty(shape, dtype=img.dtype) if dst is None else dst
    result[:top] = fill
    result[top + height :] = fill
    result[top : top + height, :left] = fill
    result[top : top + height, left + width :] = fill
    result[top : top + height, left : left + width] = img
    return cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]", result)


def _tensor_pad_fill(value: float | None, dtype: torch.dtype) -> float:
    """Convert a scalar border value the way OpenCV does for the tensor dtype."""
    if value is None:
        return 0
    if dtype == torch.uint8:
        return min(max(round(value), 0), 255)
    with np.errstate(over="ignore"):
        fill = np.float32(value)
        return float(np.float16(fill) if dtype == torch.float16 else fill)


def _tensor_pad_border_supported(
    img: torch.Tensor,
    border_type: int,
    value: float | tuple[float, ...] | np.ndarray | None,
    pads: tuple[int, int, int, int],
) -> bool:
    if border_type == cv2.BORDER_CONSTANT:
        return value is None or isinstance(value, (int, float))
    if border_type == cv2.BORDER_REPLICATE:
        return True
    if border_type == cv2.BORDER_REFLECT_101:
        # Torch reflection rejects padding at least as large as the padded axis.
        top, bottom, left, right = pads
        return max(top, bottom) < img.shape[-2] and max(left, right) < img.shape[-1]
    return False


def _use_tensor_pad(
    img: torch.Tensor,
    layout: TensorImageLayout | None,
    border_type: int,
    value: float | tuple[float, ...] | np.ndarray | None,
    pads: tuple[int, int, int, int],
) -> bool:
    """Select ``torch.nn.functional.pad`` over the per-image OpenCV bridge for measured regions."""
    if not (_MACOS_ARM64 or _LINUX_X86_64) or layout not in ("CHW", "NCHW"):
        return False
    channels = img.shape[-3]
    if (layout == "CHW" and channels == 1) or not _tensor_pad_border_supported(img, border_type, value, pads):
        return False
    if img.dtype != torch.float16 or border_type == cv2.BORDER_CONSTANT:
        return True
    if _LINUX_X86_64:
        return channels == 3 and img.numel() <= _LINUX_FLOAT16_TENSOR_PAD_MAX_ELEMENTS
    return channels >= 3


def _copy_make_border_tensor_pad(
    img: torch.Tensor,
    top: int,
    bottom: int,
    left: int,
    right: int,
    border_type: int,
    value: float | None,
) -> torch.Tensor:
    padding = (int(left), int(right), int(top), int(bottom))
    if border_type == cv2.BORDER_CONSTANT:
        return torch_f.pad(img, padding, value=_tensor_pad_fill(value, img.dtype))
    mode = "replicate" if border_type == cv2.BORDER_REPLICATE else "reflect"
    if img.dtype == torch.float16:
        return torch_f.pad(img.to(torch.float32), padding, mode=mode).to(torch.float16)
    return torch_f.pad(img, padding, mode=mode)


@overload
def copy_make_border(
    img: ArrayT,
    top: int,
    bottom: int,
    left: int,
    right: int,
    border_type: int = cv2.BORDER_CONSTANT,
    value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: ArrayT | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> ArrayT: ...


@overload
def copy_make_border(
    img: torch.Tensor,
    top: int,
    bottom: int,
    left: int,
    right: int,
    border_type: int = cv2.BORDER_CONSTANT,
    value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> torch.Tensor: ...


def copy_make_border(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor,
    top: int,
    bottom: int,
    left: int,
    right: int,
    border_type: int = cv2.BORDER_CONSTANT,
    value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor:
    """Pad image with border. Drop-in for cv2.copyMakeBorder with multi-channel support.

    Images above the OpenCV channel limit are processed in chunks of up to 4 channels. Per-channel
    BORDER_CONSTANT values (C > 4, len>4, non-uniform) are filled with NumPy. Otherwise uses
    cv2.copyMakeBorder directly.

    Args:
        img: (H, W, C) uint8, float16, or float32 image.
        top: Padding in pixels on top.
        bottom: Padding in pixels on bottom.
        left: Padding in pixels on left.
        right: Padding in pixels on right.
        border_type: cv2.BORDER_CONSTANT, BORDER_REPLICATE, etc.
        value: Fill value for BORDER_CONSTANT. Scalar or per-channel array.
        layout: Required for Tensor input; selects CHW or NCHW.
        dst: Optional pre-allocated output array.

    Returns:
        Padded image, shape (H+top+bottom, W+left+right, C).
    """
    if isinstance(img, torch.Tensor):
        if dst is None and _use_tensor_pad(img, layout, border_type, value, (top, bottom, left, right)):
            return _copy_make_border_tensor_pad(
                img,
                top,
                bottom,
                left,
                right,
                border_type,
                cast("float | None", value),
            )
        dst_view = tensor_to_numpy_channel_last(dst, layout) if isinstance(dst, torch.Tensor) else dst
        result = dispatch_tensor_image(
            img,
            layout,
            copy_make_border,
            top,
            bottom,
            left,
            right,
            border_type,
            value,
            dst=dst_view,
        )
        return dst if isinstance(dst, torch.Tensor) else result

    dst = cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None", dst)

    if img.shape[-1] == 1 and dst is None:
        output_height = img.shape[0] + top + bottom
        output_width = img.shape[1] + left + right
        if output_height > 0 and output_width > 0:
            dst = np.empty((output_height, output_width, 1), dtype=img.dtype)

    num_channels = get_num_channels(img)
    border_value_cv2 = _border_value_for_cv2(value) if value is not None else 0

    if num_channels > MAX_OPENCV_WORKING_CHANNELS and border_value_cv2 is None and value is not None:
        if border_type == cv2.BORDER_CONSTANT:
            return _copy_make_border_constant_channels(img, top, bottom, left, right, value, dst=dst)
        # OpenCV reads the fill value only for constant borders.
        border_value_cv2 = 0

    border_value_arg = cast("float | tuple[float, ...]", border_value_cv2)

    if num_channels > _MAX_OPENCV_CHANNELS:
        return cast(
            "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
            maybe_process_in_chunks(
                cv2.copyMakeBorder,
                top=top,
                bottom=bottom,
                left=left,
                right=right,
                borderType=border_type,
                value=border_value_arg,
                dst=dst,
            )(img),
        )

    return cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
        cv2.copyMakeBorder(
            img,
            top,
            bottom,
            left,
            right,
            borderType=border_type,
            value=border_value_arg,
            dst=dst,
        ),
    )


def _remap_chunked(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    map_x: np.ndarray,
    map_y: np.ndarray,
    interpolation: int,
    border_mode: int,
    border_value: float | tuple[float, ...] | np.ndarray,
    dst: np.ndarray | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Chunk remap when per-channel border_value has len > 4."""
    channel_values = np.array(border_value, dtype=np.float64).flatten()
    return _apply_in_chunks(
        img,
        channel_values,
        lambda chunk, bv: cast(
            "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
            cv2.remap(chunk, map_x, map_y, interpolation, borderMode=border_mode, borderValue=bv),
        ),
        dst=dst,
    )


def _is_positive_zero_border_value(
    border_value: float | tuple[float, ...] | np.ndarray | None,
) -> bool:
    if border_value is None:
        return True
    if isinstance(border_value, (int, float, np.integer, np.floating)) and not isinstance(border_value, bool):
        return border_value == 0 and not bool(np.signbit(np.float64(border_value)))
    values = np.asarray(border_value)
    return (
        values.size > 0
        and bool(np.all(values == 0))
        and not bool(np.any(np.signbit(values.astype(np.float64, copy=False))))
    )


def _remap_float16_nearest(
    img: NDArray[np.float16],
    map_x: np.ndarray,
    map_y: np.ndarray,
    interpolation: int,
    border_mode: int,
    border_value: float | tuple[float, ...] | np.ndarray | None,
    dst: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None:
    if (
        not img.flags.c_contiguous
        or not map_x.flags.c_contiguous
        or not map_y.flags.c_contiguous
        or interpolation != cv2.INTER_NEAREST
        or border_mode != cv2.BORDER_CONSTANT
        or not _is_positive_zero_border_value(border_value)
    ):
        return None
    if dst is not None and (
        not dst.flags.c_contiguous
        or dst is img
        or np.shares_memory(dst, img)
        or dst.shape[:2] != map_x.shape[:2]
        or dst.shape[-1] != img.shape[-1]
    ):
        return None

    source = _float16_nearest_integer_source(img)
    if source is None:
        return None

    if dst is not None:
        destination = dst.view(source.dtype).reshape(*map_x.shape[:2], source.shape[-1])
    else:
        destination = np.empty((*map_x.shape[:2], source.shape[-1]), dtype=source.dtype)
    remap_map_x, _ = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2, nninterpolation=True)
    result = cv2.remap(
        source,
        remap_map_x,
        None,
        interpolation=interpolation,
        borderMode=border_mode,
        borderValue=0,
        dst=destination,
    )
    if dst is not None:
        return dst
    return cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
        result.view(np.float16).reshape(*map_x.shape[:2], img.shape[-1]),
    )


# For these borders OpenCV's 1-2 channel uint8 kernels round float nearest maps half up; 3+ channels round half to even.
_REMAP_UINT8_HALF_UP_BORDERS = {cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE}


def _remap_two_channel_uint8_nearest(
    img: NDArray[np.uint8],
    fixed_map: np.ndarray,
    border_mode: int,
    border_value: float | tuple[float, ...] | None,
    dst: NDArray[np.uint8] | None,
) -> NDArray[np.uint8]:
    """Move each two-byte pixel as one uint16, which is faster than OpenCV's two-channel fixed-point kernel."""
    source = img if img.strides[-1] == 1 else np.ascontiguousarray(img)
    result = np.empty((*fixed_map.shape[:2], 2), dtype=np.uint8) if dst is None else dst
    # OpenCV pads a short border value with zeros and rounds it half to even.
    values = 0 if border_value is None else border_value
    fill = np.clip(np.rint((*np.ravel(values), 0.0)[:2]), 0, 255).astype(np.uint8)
    cv2.remap(
        source.view(np.uint16),
        fixed_map,
        None,
        interpolation=cv2.INTER_NEAREST,
        borderMode=border_mode,
        borderValue=int(fill.view(np.uint16)[0]),
        dst=result.view(np.uint16),
    )
    return result


def _remap_float16(
    img: NDArray[np.float16],
    map_x: np.ndarray,
    map_y: np.ndarray,
    interpolation: int,
    border_mode: int,
    border_value: float | tuple[float, ...] | np.ndarray | None,
    dst: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    nearest_result = _remap_float16_nearest(img, map_x, map_y, interpolation, border_mode, border_value, dst)
    if nearest_result is not None:
        return nearest_result
    wide_result = remap(
        _cast_float_numpy(img, np.float32, vector_field=True),
        map_x,
        map_y,
        interpolation,
        border_mode,
        border_value,
    )
    return _cast_float_numpy(wide_result, np.float16, out=cast("NDArray[np.float16] | None", dst), vector_field=True)


@overload
def remap(
    img: ArrayT,
    map_x: np.ndarray,
    map_y: np.ndarray,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: ArrayT | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> ArrayT: ...


@overload
def remap(
    img: torch.Tensor,
    map_x: np.ndarray,
    map_y: np.ndarray,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> torch.Tensor: ...


def remap(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor,
    map_x: np.ndarray,
    map_y: np.ndarray,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: float | tuple[float, ...] | np.ndarray | None = None,
    dst: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    *,
    layout: TensorImageLayout | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor:
    """Remap image. Drop-in for cv2.remap with multi-channel support.

    cv2.remap works for >4 channels up to its encoded channel limit when
    interpolation is NEAREST, LINEAR, or AREA and border_value is scalar or
    len<=4. We chunk when:
    - C exceeds OpenCV's encoded channel limit
    - C > 4 AND (interpolation in {CUBIC, LANCZOS4} OR per-channel border_value len>4)

    Nearest remaps with float32 maps sample the same pixels for every channel count: where OpenCV's uint8 kernels
    would not, maps are first converted to fixed point, which rounds half to even. OpenCV can still differ between
    channel counts for reflect and wrap borders at coordinates beyond the int16 range.

    Contiguous NumPy float16 nearest remaps with the default zero border convert maps to fixed-point before using
    integer pixel views for C=1/3/9. This preserves float32 tie rounding; other float16 paths use float32 working data.

    Args:
        img: (H, W, C) uint8, float16, or float32 image.
        map_x: X-coordinate map, shape (H, W), float32.
        map_y: Y-coordinate map, shape (H, W), float32.
        interpolation: cv2.INTER_*.
        border_mode: cv2.BORDER_*.
        border_value: Scalar, tuple, or array. Per-channel len>4 triggers chunking.
        dst: Optional pre-allocated output array.
        layout: Required for Tensor input; selects CHW or NCHW.

    Returns:
        Remapped image, same shape as input.
    """
    result: np.ndarray | torch.Tensor
    if isinstance(img, torch.Tensor):
        map_x_numpy = tensor_operand_to_numpy(map_x, layout)
        map_y_numpy = tensor_operand_to_numpy(map_y, layout)
        dst_view = tensor_to_numpy_channel_last(dst, layout) if isinstance(dst, torch.Tensor) else dst
        result = dispatch_tensor_image(
            img,
            layout,
            remap,
            map_x_numpy,
            map_y_numpy,
            interpolation,
            border_mode,
            border_value,
            dst=dst_view,
        )
        return dst if isinstance(dst, torch.Tensor) else result

    dst = cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None", dst)

    # OpenCV reads two maps that share memory as one interleaved map, past the end of the buffer.
    if map_y is not None and map_x.ctypes.data == map_y.ctypes.data:
        map_y = map_y.copy()

    if img.dtype == np.float16:
        return _remap_float16(
            cast("NDArray[np.float16]", img),
            map_x,
            map_y,
            interpolation,
            border_mode,
            border_value,
            dst,
        )

    if img.shape[-1] == 1 and dst is None:
        dst = np.empty((*map_x.shape[:2], 1), dtype=img.dtype)

    num_channels = get_num_channels(img)
    border_value_cv2 = _border_value_for_chunks(border_value, border_mode)

    needs_chunk = num_channels > MAX_OPENCV_WORKING_CHANNELS and (
        num_channels > _MAX_OPENCV_CHANNELS or interpolation in _REMAP_INTERP_NEEDS_CHUNK or border_value_cv2 is None
    )
    if img.dtype == np.uint8 and interpolation == cv2.INTER_NEAREST and map_x.dtype == np.float32:
        # Chunking can leave one-channel tails.
        half_up = (num_channels == 1 or needs_chunk) and border_mode in _REMAP_UINT8_HALF_UP_BORDERS
        if num_channels == 2 or half_up:
            map_x, map_y = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2, nninterpolation=True)
        if num_channels == 2:
            return _remap_two_channel_uint8_nearest(
                cast("NDArray[np.uint8]", img),
                map_x,
                border_mode,
                border_value_cv2,
                cast("NDArray[np.uint8] | None", dst),
            )

    if needs_chunk:
        if border_value_cv2 is None and border_value is not None:
            return _remap_chunked(img, map_x, map_y, interpolation, border_mode, border_value, dst=dst)
        return maybe_process_in_chunks(
            cv2.remap,
            map_x,
            map_y,
            interpolation=interpolation,
            borderMode=border_mode,
            borderValue=border_value_cv2,
            dst=dst,
        )(img)

    return cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
        cv2.remap(
            img,
            map_x,
            map_y,
            interpolation=interpolation,
            borderMode=border_mode,
            borderValue=border_value_cv2 or 0,
            dst=dst,
        ),
    )


def _resize_float16_nearest(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    dsize: tuple[int, int],
    fx: float,
    fy: float,
    interpolation: int,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None:
    if interpolation != cv2.INTER_NEAREST or dsize[0] <= 0 or dsize[1] <= 0:
        return None

    if not img.flags.c_contiguous:
        height, width, channels = img.shape[-3], img.shape[-2], img.shape[-1]
        has_dense_pixels = img.strides[-1] == img.itemsize and img.strides[-2] == channels * img.itemsize
        is_half_size = height % 2 == 0 and width % 2 == 0 and dsize == (width // 2, height // 2)
        if is_half_size and (channels == 1 or not has_dense_pixels):
            return img[::2, ::2].copy(order="C")
        if not has_dense_pixels:
            return None
    elif img.shape[-1] == 1:
        height, width = img.shape[-3], img.shape[-2]
        if height % 2 == 0 and width % 2 == 0 and dsize == (width // 2, height // 2):
            return img[::2, ::2].copy(order="C")

    # Nearest resize copies samples, so CV_16U can move each float16 bit unchanged.
    source_u16 = img.view(np.uint16)
    destination = np.empty((dsize[1], dsize[0], img.shape[-1]), dtype=np.uint16)
    result_u16 = cv2.resize(source_u16, dsize, fx=fx, fy=fy, interpolation=interpolation, dst=destination)
    return cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]", result_u16.view(np.float16))


def _resolve_resize_dsize(
    image_shape: tuple[int, ...],
    dsize: tuple[int, int],
    fx: float,
    fy: float,
) -> tuple[int, int]:
    if dsize == (0, 0):
        if fx <= 0 or fy <= 0:
            msg = "When dsize is (0, 0), fx and fy must be positive to compute the output size."
            raise ValueError(msg)
        width = round(image_shape[1] * fx)
        height = round(image_shape[0] * fy)
        if width <= 0 or height <= 0:
            msg = f"Computed dsize from fx and fy is invalid: ({width}, {height})."
            raise ValueError(msg)
        return width, height
    if (dsize[0] == 0 or dsize[1] == 0) and fx > 0 and fy > 0:
        width = round(image_shape[1] * fx)
        height = round(image_shape[0] * fy)
        if width > 0 and height > 0:
            return width, height
    return dsize


def _resize_numpy(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    dsize: tuple[int, int],
    fx: float,
    fy: float,
    interpolation: int,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    if img.shape[-1] == 1 and dsize[0] > 0 and dsize[1] > 0:
        destination = np.empty((dsize[1], dsize[0], 1), dtype=img.dtype)
        return cast(
            "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
            cv2.resize(img, dsize, fx=fx, fy=fy, interpolation=interpolation, dst=destination),
        )
    return cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
        cv2.resize(img, dsize, fx=fx, fy=fy, interpolation=interpolation),
    )


def _resize_tensor_float16(
    img: torch.Tensor,
    layout: TensorImageLayout | None,
    dsize: tuple[int, int],
    interpolation: int,
) -> torch.Tensor | None:
    if layout is None or not img.is_contiguous() or dsize[0] <= 0 or dsize[1] <= 0:
        return None

    channels = img.shape[0] if layout == "CHW" else img.shape[1]
    batched = img.unsqueeze(0) if layout == "CHW" else img
    output_size = (dsize[1], dsize[0])
    if (
        interpolation == cv2.INTER_NEAREST
        and img.numel() >= _RESIZE_TENSOR_FLOAT16_NEAREST_MIN_ELEMENTS
        and (layout == "NCHW" or channels >= 3)
    ):
        result = torch_f.interpolate(batched, size=output_size, mode="nearest")
        return result.squeeze(0) if layout == "CHW" else result

    # The OpenCV float32 bridge is faster for upscales; Torch keeps downscales, mixed axis changes,
    # and channel counts beyond the OpenCV limit.
    uses_opencv_bridge = dsize[0] >= img.shape[-1] and dsize[1] >= img.shape[-2] and channels <= _MAX_OPENCV_CHANNELS
    if (
        interpolation == cv2.INTER_LINEAR
        and img.numel() >= _RESIZE_TENSOR_FLOAT16_LINEAR_MIN_ELEMENTS
        and channels >= 3
        and not uses_opencv_bridge
    ):
        result = torch_f.interpolate(
            batched.to(torch.float32),
            size=output_size,
            mode="bilinear",
            align_corners=False,
        ).to(torch.float16)
        return result.squeeze(0) if layout == "CHW" else result
    return None


_UINT8_LINEAR_HALF_STRIP_ROWS = 32


def _resize_uint8_linear_half_strips(
    img: NDArray[np.uint8],
    dsize: tuple[int, int],
) -> NDArray[np.uint8] | None:
    """Pack high-channel uint8 planes in 32-row strips for exact 2x linear downsampling."""
    if img.ndim != 3:
        return None
    height, width, channels = img.shape
    if height <= 0 or width <= 0 or height % 2 != 0 or width % 2 != 0:
        return None
    out_width, out_height = width // 2, height // 2
    if dsize != (out_width, out_height):
        return None
    output = np.empty((out_height, out_width, channels), dtype=np.uint8)
    for y in range(0, height, _UINT8_LINEAR_HALF_STRIP_ROWS):
        y_end = min(y + _UINT8_LINEAR_HALF_STRIP_ROWS, height)
        rows = y_end - y
        packed = np.ascontiguousarray(img[y:y_end].transpose(2, 0, 1)).reshape(channels * rows, width)
        resized = cv2.resize(packed, (out_width, channels * (rows // 2)), interpolation=cv2.INTER_LINEAR)
        output[y // 2 : y_end // 2] = resized.reshape(channels, rows // 2, out_width).transpose(1, 2, 0)
    return output


@overload
def resize(
    img: ArrayT,
    dsize: tuple[int, int],
    fx: float = 0.0,
    fy: float = 0.0,
    interpolation: int = cv2.INTER_LINEAR,
    *,
    layout: TensorImageLayout | None = None,
) -> ArrayT: ...


@overload
def resize(
    img: torch.Tensor,
    dsize: tuple[int, int],
    fx: float = 0.0,
    fy: float = 0.0,
    interpolation: int = cv2.INTER_LINEAR,
    *,
    layout: TensorImageLayout | None = None,
) -> torch.Tensor: ...


def resize(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor,
    dsize: tuple[int, int],
    fx: float = 0.0,
    fy: float = 0.0,
    interpolation: int = cv2.INTER_LINEAR,
    *,
    layout: TensorImageLayout | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor:
    """Resize image. Drop-in for cv2.resize with full multi-channel support.

    cv2.resize with INTER_AREA asserts cn <= 4 internally on downscale, so 5+ channel images
    being downscaled with INTER_AREA are processed in chunks of up to 4 channels, as are images
    above the OpenCV channel limit (uint8 linear: one plane at a time). All other cases are passed
    directly to cv2.resize.
    Contiguous float16 NCHW and multi-channel CHW Tensors use native CPU nearest interpolation from 61,440 elements;
    single-channel CHW keeps the existing route. For linear interpolation, multi-channel Tensors that shrink an axis
    use float32 Torch interpolation and cast back to float16; upscales use the float32 OpenCV bridge. NumPy inputs use
    the float32 OpenCV path except for bit-preserving nearest routes.

    Args:
        img: (H, W, C) image. uint8, float16, or float32.
        dsize: (width, height) output size. Pass (0, 0) and use fx/fy for scale factors.
        fx: Scale factor along the horizontal axis. Used only when dsize is (0, 0).
        fy: Scale factor along the vertical axis. Used only when dsize is (0, 0).
        interpolation: Interpolation flag (cv2.INTER_LINEAR, INTER_NEAREST, INTER_CUBIC,
            INTER_AREA, INTER_LANCZOS4, etc.).
        layout: Required for Tensor input; selects CHW or NCHW.

    Returns:
        Resized image with same dtype and channel count as input.
    """
    if isinstance(img, torch.Tensor):
        if img.dtype == torch.float16:
            half_result = _resize_tensor_float16(img, layout, dsize, interpolation)
            if half_result is not None:
                return half_result
        return dispatch_tensor_image(img, layout, resize, dsize, fx, fy, interpolation)

    if img.shape[-1] > _MAX_OPENCV_CHANNELS:
        if img.dtype == np.uint8 and interpolation == cv2.INTER_LINEAR:
            resolved_dsize = _resolve_resize_dsize(img.shape, dsize, fx, fy)
            strip_result = _resize_uint8_linear_half_strips(cast("NDArray[np.uint8]", img), resolved_dsize)
            if strip_result is not None:
                return strip_result
            # upstream: opencv/opencv#31627 (open; fix is PR #31547, open): serial uint8 linear accuracy at 1 and 4
            # channels; then re-measure routes.
            # OpenCV's multi-channel uint8 linear kernels round differently from the single-channel one.
            return np.dstack(
                [
                    cv2.resize(img[..., channel], resolved_dsize, interpolation=interpolation)
                    for channel in range(img.shape[-1])
                ],
            )
        return maybe_process_in_chunks(resize, dsize=dsize, fx=fx, fy=fy, interpolation=interpolation)(img)

    dsize = _resolve_resize_dsize(img.shape, dsize, fx, fy)

    if img.dtype == np.float16:
        nearest_result = _resize_float16_nearest(img, dsize, fx, fy, interpolation)
        if nearest_result is not None:
            return nearest_result
        # upstream: opencv/opencv#30216 (open; PR #30397 open): remove the float32 widening when the minimum OpenCV in
        # pyproject.toml ships CV_16F resize.
        result = resize(_cast_float_numpy(img, np.float32), dsize, fx, fy, interpolation)
        return _cast_float_numpy(result, np.float16)

    num_channels = get_num_channels(img)
    is_downscale = dsize[0] < img.shape[1] or dsize[1] < img.shape[0]
    # upstream: opencv/opencv#31026 (PR merged 2026-11-27, unreleased after 5.1.0): triggers on any downscale; confirm
    # integer factors work, then remove.
    if num_channels > MAX_OPENCV_WORKING_CHANNELS and interpolation == cv2.INTER_AREA and is_downscale:
        return maybe_process_in_chunks(cv2.resize, dsize=dsize, fx=fx, fy=fy, interpolation=interpolation)(img)

    return _resize_numpy(img, dsize, fx, fy, interpolation)


_RESIZE3D_NUMPY_PER_SLICE_MAX_ELEMENTS = 1_000_000
_RESIZE3D_TORCH_NUMPY_BRIDGE_MIN_OUTPUT_ELEMENTS = 10_000
_RESIZE3D_TORCH_NUMPY_BRIDGE_MANY_CHANNELS = 5
# Channel-last float XY-only growth with many channels loses to native Torch above this input size.
_RESIZE3D_TORCH_NUMPY_BRIDGE_CHANNEL_LAST_XY_UP_MAX_ELEMENTS = 1_048_576
# Channel-last XY-only shrink: the bridge loses to native Torch below this input size.
_RESIZE3D_TORCH_NUMPY_BRIDGE_XY_DOWN_MIN_ELEMENTS = 262_144
# uint8 depth-only resize: the bridge ties or loses below this output size.
_RESIZE3D_TORCH_NUMPY_BRIDGE_UINT8_Z_MIN_OUTPUT_ELEMENTS = 131_072
_RESIZE3D_XY_MIN_PLANE_ELEMENTS = 16_384
# uint8 linear per-plane OpenCV resizing: smallest H*W*C plane for H/W-only and depth-up routes (C >= 2).
_RESIZE3D_UINT8_SLICE_MIN_PLANE_ELEMENTS = 3_840
# Single-channel planes lose below about 5k elements (audit: 0.63x at 5,120, 1.9x at 1,280).
_RESIZE3D_UINT8_SLICE_SINGLE_CHANNEL_MIN_PLANE_ELEMENTS = 5_120
# Linux x86-64 single-channel H/W growth (xy_up and mixed up/down): the per-plane route measured 0.75-0.95x of the
# fallback at 5,120 elements, a tie to 1.12x at 10,240 and 1.14-1.68x from 20,480.
_LINUX_RESIZE3D_UINT8_SLICE_SINGLE_CHANNEL_GROW_MIN_PLANE_ELEMENTS = 10_240
# Smallest plane for the three-channel all-axis shrink, which replaces the Torch route.
_MACOS_RESIZE3D_UINT8_SLICE_DOWN_MIN_PLANE_ELEMENTS = 3_840
_LINUX_RESIZE3D_UINT8_SLICE_DOWN_MIN_PLANE_ELEMENTS = 15_360


def _resize3d_axis_packing(
    volume: np.ndarray,
    axis: int,
    output_size: int,
    interpolation: int,
) -> np.ndarray:
    """Resize one DHWC spatial axis through a channel-safe packed 2D call."""
    depth, height, width, channels = volume.shape
    if volume.shape[axis] == output_size:
        return volume

    resized: np.ndarray
    if axis == 0:
        flattened = volume.transpose(1, 2, 0, 3).reshape(height * width, depth, channels)
        resized = resize(flattened, (output_size, height * width), interpolation=interpolation)
        return cast("np.ndarray", resized.reshape(height, width, output_size, channels).transpose(2, 0, 1, 3))
    if axis == 1:
        flattened = volume.transpose(0, 2, 1, 3).reshape(depth * width, height, channels)
        resized = resize(flattened, (output_size, depth * width), interpolation=interpolation)
        return cast("np.ndarray", resized.reshape(depth, width, output_size, channels).transpose(0, 2, 1, 3))

    flattened = volume.reshape(depth * height, width, channels)
    resized = resize(flattened, (output_size, depth * height), interpolation=interpolation)
    return resized.reshape(depth, height, output_size, channels)


def _axis_interpolation(input_size: int, output_size: int, interpolation: int, antialias: bool) -> int:
    """Select area resampling only for a NumPy axis that shrinks."""
    return cv2.INTER_AREA if antialias and output_size < input_size else interpolation


def _resize3d_numpy_axis_packing(
    volume: np.ndarray,
    size: tuple[int, int, int],
    interpolation: int,
    antialias: bool,
) -> np.ndarray:
    """Three independent axis passes; fallback for high packed channel counts and mixed antialiasing."""
    result = volume
    for axis, output_size in enumerate(size):
        axis_interpolation = _axis_interpolation(result.shape[axis], output_size, interpolation, antialias)
        result = _resize3d_axis_packing(result, axis, output_size, axis_interpolation)
    return result


def _can_resize3d_numpy_nearest_take(volume: np.ndarray, size: tuple[int, int, int]) -> bool:
    """Select the measured regions where one np.take per axis beats the OpenCV nearest routes."""
    depth, height, width, channels = volume.shape
    new_depth, new_height, new_width = size
    if max(depth, height, width) > _RESIZE3D_NEAREST_TAKE_MAX_AXIS:
        return False
    if (new_height, new_width) == (height, width):
        return True
    if new_depth == depth:
        if (new_height < height and new_width > width) or (new_height > height and new_width < width):
            return bool(channels > 1)
        if new_height > height and new_width > width:
            return bool(channels > MAX_OPENCV_WORKING_CHANNELS)
        return False
    if new_height < height and new_width < width:
        return channels > 1 or volume.size >= _RESIZE3D_NEAREST_TAKE_SINGLE_CHANNEL_MIN_ELEMENTS
    if new_height > height and new_width > width:
        return channels >= 3 and (
            new_depth < depth
            or volume.itemsize == 1
            or channels >= 4
            or depth * channels > _RESIZE3D_NEAREST_TAKE_FLOAT_UPSCALE_PACKED_CHANNELS
        )
    return False


def _resize3d_nearest_indices(input_size: int, output_size: int) -> np.ndarray:
    """Return the source indices OpenCV nearest resizing selects, computed by OpenCV itself."""
    row = np.arange(input_size, dtype=np.float32).reshape(1, input_size)
    resized = cv2.resize(row, (output_size, 1), interpolation=cv2.INTER_NEAREST)
    return cast("np.ndarray", resized.astype(np.intp).reshape(output_size))


def _resize3d_numpy_nearest_take(volume: np.ndarray, size: tuple[int, int, int]) -> np.ndarray:
    """Gather nearest voxels one axis at a time: shrinking axes first, then H/W growth, then depth growth."""

    def cost_order(axis: int) -> tuple[bool, bool, float]:
        grows = size[axis] > volume.shape[axis]
        return size[axis] >= volume.shape[axis], axis == 0 and grows, size[axis] / volume.shape[axis]

    result = volume
    for axis in sorted(range(3), key=cost_order):
        if size[axis] != volume.shape[axis]:
            result = np.take(result, _resize3d_nearest_indices(volume.shape[axis], size[axis]), axis=axis)
    return result


def _resize3d_numpy_linear_axis(volume: np.ndarray, axis: int, output_size: int) -> np.ndarray:
    """Apply one half-pixel linear axis pass in float32 without OpenCV channel packing."""
    input_size = volume.shape[axis]
    if input_size == output_size:
        return volume

    output_coordinates = np.arange(output_size, dtype=np.float32)
    scale = np.float32(input_size) / np.float32(output_size)
    source_coordinates = (output_coordinates + np.float32(0.5)) * scale - np.float32(0.5)
    source_floor = np.floor(source_coordinates).astype(np.intp)
    left = np.clip(source_floor, 0, input_size - 1)
    right = np.clip(source_floor + 1, 0, input_size - 1)
    weight_shape = [1] * volume.ndim
    weight_shape[axis] = output_size
    right_weight = (source_coordinates - source_floor.astype(np.float32)).reshape(weight_shape)
    left_values = np.take(volume, left, axis=axis)
    right_values = np.take(volume, right, axis=axis)
    np.multiply(left_values, np.float32(1.0) - right_weight, out=left_values)
    np.multiply(right_values, right_weight, out=right_values)
    np.add(left_values, right_values, out=left_values)
    return cast("np.ndarray", left_values)


def _resize3d_numpy_linear_three_pass(volume: np.ndarray, size: tuple[int, int, int]) -> np.ndarray:
    """Resize DHWC linearly with full-float intermediates and one final uint8 rounding step."""
    result = _cast_float_numpy(volume, np.float32)
    for axis, output_size in enumerate(size):
        result = _resize3d_numpy_linear_axis(result, axis, output_size)
    if volume.dtype == np.uint8:
        return np.asarray(np.minimum(result + np.float32(0.5), np.float32(255)).astype(np.uint8))
    if volume.dtype == np.float16:
        return _cast_float_numpy(result, np.float16)
    return result


def _resize3d_numpy_linear_depth_one(volume: np.ndarray, size: tuple[int, int, int]) -> np.ndarray:
    """Reduce depth to one slice before resizing the other axes in float32."""
    if volume.dtype == np.uint8 and _can_resize3d_numpy_torch(volume, cv2.INTER_LINEAR, antialias=False):
        return _resize3d_numpy_torch_cpu(volume, size)

    depth = volume.shape[0]
    source_z = np.float32(depth) * np.float32(0.5) - np.float32(0.5)
    lower = int(source_z)
    upper = min(lower + 1, depth - 1)
    right_weight = source_z - np.float32(lower)

    working = _cast_float_numpy(volume[lower : upper + 1], np.float32)
    result = np.multiply(working[:1], np.float32(1.0) - right_weight, order="C")
    result += working[-1:] * right_weight
    for axis in (1, 2):
        result = _resize3d_numpy_linear_axis(result, axis, size[axis])
    if volume.dtype == np.uint8:
        return np.asarray(np.minimum(result + np.float32(0.5), np.float32(255)).astype(np.uint8))
    if volume.dtype == np.float16:
        return _cast_float_numpy(result, np.float16)
    return result


def _can_resize3d_float32_depth_one_torch(volume: np.ndarray, size: tuple[int, int, int]) -> bool:
    """Float32 depth-to-one resizes that also change H/W are faster through Torch at every size."""
    if volume.dtype != np.float32 or size[1:] == volume.shape[1:3]:
        return False
    all_hw_up = size[1] > volume.shape[1] and size[2] > volume.shape[2]
    return not (_LINUX_X86_64 and volume.shape[-1] == 1 and all_hw_up)


def _resize3d_numpy_linear_depth_one_dispatch(
    volume: np.ndarray,
    size: tuple[int, int, int],
    torch_compatible: bool,
) -> np.ndarray:
    if torch_compatible and (volume.dtype == np.uint8 or _can_resize3d_float32_depth_one_torch(volume, size)):
        return _resize3d_numpy_torch_cpu(volume, size)
    if volume.dtype != np.uint8 and volume.size >= _RESIZE3D_DEPTH_ONE_MIN_ELEMENTS:
        return _resize3d_numpy_linear_depth_one(volume, size)
    return _resize3d_numpy_linear_three_pass(volume, size)


def _resize3d_numpy_per_slice(
    volume: np.ndarray,
    size: tuple[int, int, int],
    interpolation: int,
    antialias: bool,
) -> np.ndarray:
    """Resize H/W per slice, then resize depth only when it changes."""
    depth, height, width, channels = volume.shape
    result = volume
    if (height, width) != size[1:]:
        hw_interpolation = _axis_interpolation(height, size[1], interpolation, antialias)
        result = np.empty((depth, size[1], size[2], channels), dtype=volume.dtype)
        for index in range(depth):
            result[index] = resize(volume[index], (size[2], size[1]), interpolation=hw_interpolation)
    if result.shape[0] != size[0]:
        depth_interpolation = _axis_interpolation(result.shape[0], size[0], interpolation, antialias)
        result = _resize3d_axis_packing(result, 0, size[0], depth_interpolation)
    return result


# upstream: pytorch/pytorch#191896 (open): remove the antialias exclusion when 5D trilinear supports antialias.
def _can_resize3d_numpy_torch(volume: np.ndarray, interpolation: int, antialias: bool) -> bool:
    """Check that a NumPy volume can share CPU storage with Torch without an input repair copy."""
    return (
        interpolation == cv2.INTER_LINEAR
        and not antialias
        and volume.flags.writeable
        and all(stride >= 0 for stride in volume.strides)
    )


def _resize3d_numpy_torch_cpu(volume: np.ndarray, size: tuple[int, int, int]) -> np.ndarray:
    """Use the measured full NumPy DHWC → Torch CDHW → NumPy route for selected CPU regions."""
    tensor = numpy_to_tensor_layout(volume, "CDHW")
    result = _resize3d_torch_cpu(tensor, size, cv2.INTER_LINEAR)
    return tensor_to_numpy_channel_last(result, "CDHW")


def _can_resize3d_joint_hw(volume: np.ndarray, size: tuple[int, int, int], antialias: bool) -> bool:
    """Check whether packing D*C as OpenCV channels preserves the requested antialias semantics."""
    if volume.shape[0] * volume.shape[-1] > _MAX_OPENCV_CHANNELS:
        return False
    if not antialias:
        return True

    source_height, source_width = volume.shape[1:3]
    target_height, target_width = size[1:]
    directions = {
        target_size > source_size
        for source_size, target_size in ((source_height, target_height), (source_width, target_width))
        if target_size != source_size
    }
    return len(directions) <= 1


def _resize3d_numpy_joint_hw(
    volume: np.ndarray,
    size: tuple[int, int, int],
    interpolation: int,
    antialias: bool,
) -> np.ndarray:
    """Resize H/W together, then depth; reduces one interpolation pass when D*C fits OpenCV."""
    depth, height, width, channels = volume.shape
    result = volume

    if (height, width) != size[1:]:
        hw_interpolation = _axis_interpolation(height, size[1], interpolation, antialias)
        packed = result.transpose(1, 2, 0, 3).reshape(height, width, depth * channels)
        resized_hw = resize(packed, (size[2], size[1]), interpolation=hw_interpolation)
        result = resized_hw.reshape(size[1], size[2], depth, channels).transpose(2, 0, 1, 3)

    if result.shape[0] != size[0]:
        depth_interpolation = _axis_interpolation(result.shape[0], size[0], interpolation, antialias)
        result = _resize3d_axis_packing(result, 0, size[0], depth_interpolation)
    return result


def _can_resize3d_xy_per_slice(
    volume: np.ndarray,
    size: tuple[int, int, int],
    interpolation: int,
    antialias: bool,
) -> bool:
    """Avoid tiny-plane loop overhead and fractional uint8 linear backend differences."""
    depth, height, width, channels = volume.shape
    return (
        depth > 1
        and size[0] == depth
        and size[1] < height
        and size[2] < width
        and height * width * channels >= _RESIZE3D_XY_MIN_PLANE_ELEMENTS
        and (
            volume.dtype == np.float32
            or interpolation == cv2.INTER_NEAREST
            or antialias
            or (height % size[1] == 0 and width % size[2] == 0)
        )
    )


def _can_resize3d_numpy_uint8_linear_per_slice(
    volume: np.ndarray,
    size: tuple[int, int, int],
    interpolation: int,
    antialias: bool,
) -> bool:
    """Select the measured uint8 linear regions where per-plane OpenCV resizing beats packing and Torch.

    Speed takes priority over rounding: OpenCV's one- and four-channel uint8 planes can land up to four levels from
    the float result (documented uint8 tolerance: four levels), and the three-channel all-axis shrink can differ from
    the Torch route by one level (two rarely).
    """
    if volume.dtype != np.uint8 or interpolation != cv2.INTER_LINEAR or antialias:
        return False
    depth, height, width, channels = volume.shape
    new_depth, new_height, new_width = size
    plane_elements = height * width * channels
    shrinking = (new_height < height) + (new_width < width)
    growing = (new_height > height) + (new_width > width)

    if new_depth < depth:
        if shrinking != 2:
            return False
        if channels == 1:
            return True
        down_floor = (
            _LINUX_RESIZE3D_UINT8_SLICE_DOWN_MIN_PLANE_ELEMENTS
            if _LINUX_X86_64
            else _MACOS_RESIZE3D_UINT8_SLICE_DOWN_MIN_PLANE_ELEMENTS
        )
        return bool(channels == 3 and plane_elements >= down_floor)

    hw_down_depth_up = new_depth > depth and shrinking == 2
    hw_only = new_depth == depth and ((growing == 2) or (growing == 1 and shrinking == 1))
    plane_floor = (
        _RESIZE3D_UINT8_SLICE_SINGLE_CHANNEL_MIN_PLANE_ELEMENTS
        if channels == 1
        else _RESIZE3D_UINT8_SLICE_MIN_PLANE_ELEMENTS
    )
    if _LINUX_X86_64 and channels == 1 and hw_only:
        plane_floor = _LINUX_RESIZE3D_UINT8_SLICE_SINGLE_CHANNEL_GROW_MIN_PLANE_ELEMENTS
    return bool((hw_down_depth_up or hw_only) and plane_elements >= plane_floor)


def _resize3d_numpy_measured_region(
    volume: np.ndarray,
    size: tuple[int, int, int],
    interpolation: int,
    antialias: bool,
    torch_compatible: bool,
) -> np.ndarray | None:
    """Resize the linear regions with a dedicated measured route, or return None for the general routing."""
    if interpolation == cv2.INTER_LINEAR and not antialias:
        if size[0] == 1 and volume.shape[0] != 1:
            return _resize3d_numpy_linear_depth_one_dispatch(volume, size, torch_compatible)
        if volume.dtype == np.float32 and size[1:] == volume.shape[1:3]:
            return _resize3d_numpy_linear_three_pass(volume, size)
    if _can_resize3d_numpy_uint8_linear_per_slice(volume, size, interpolation, antialias):
        return _resize3d_numpy_per_slice(volume, size, interpolation, antialias)
    return None


def _resize3d_numpy(
    volume: np.ndarray,
    size: tuple[int, int, int],
    interpolation: int,
    antialias: bool,
) -> np.ndarray:
    """Choose the measured NumPy, OpenCV, or CPU Torch full route for one DHWC volume."""
    source_size = volume.shape[:3]
    if _can_resize3d_xy_per_slice(volume, size, interpolation, antialias):
        return _resize3d_numpy_per_slice(volume, size, interpolation, antialias)

    all_down = all(target_axis < source_axis for source_axis, target_axis in zip(source_size, size, strict=True))
    all_up = all(target_axis > source_axis for source_axis, target_axis in zip(source_size, size, strict=True))
    torch_compatible = _can_resize3d_numpy_torch(volume, interpolation, antialias)

    measured_result = _resize3d_numpy_measured_region(volume, size, interpolation, antialias, torch_compatible)
    if measured_result is not None:
        return measured_result

    if all_down and torch_compatible and (volume.dtype == np.float32 or volume.shape[-1] > 1):
        return _resize3d_numpy_torch_cpu(volume, size)
    if all_down and volume.shape[-1] == 1 and volume.size <= _RESIZE3D_NUMPY_PER_SLICE_MAX_ELEMENTS:
        return _resize3d_numpy_per_slice(volume, size, interpolation, antialias)

    if (
        torch_compatible
        and volume.dtype == np.float32
        and (volume.shape[-1] > 1 or volume.size > _RESIZE3D_NUMPY_PER_SLICE_MAX_ELEMENTS)
        and (volume.shape[1] == size[1] or volume.shape[2] == size[2])
    ):
        return _resize3d_numpy_torch_cpu(volume, size)

    if volume.shape[1] == size[1] or volume.shape[2] == size[2]:
        return _resize3d_numpy_axis_packing(volume, size, interpolation, antialias)
    if _can_resize3d_joint_hw(volume, size, antialias):
        return _resize3d_numpy_joint_hw(volume, size, interpolation, antialias)
    if all_up:
        return _resize3d_numpy_per_slice(volume, size, interpolation, antialias)
    return _resize3d_numpy_axis_packing(volume, size, interpolation, antialias)


def _should_resize3d_torch_use_numpy_route(
    volume: torch.Tensor,
    size: tuple[int, int, int],
    interpolation: int,
) -> bool:
    """Select the measured Tensor regions where the NumPy/OpenCV route beats native Torch interpolation."""
    if interpolation != cv2.INTER_LINEAR:
        return False
    channels, depth, height, width = volume.shape
    new_depth, new_height, new_width = size
    is_uint8 = volume.dtype == torch.uint8
    channel_last = channels > 1 and volume.stride(0) == 1
    grows_hw = new_height > height and new_width > width

    if new_depth > depth and grows_hw:
        output_elements = channels * new_depth * new_height * new_width
        return output_elements >= _RESIZE3D_TORCH_NUMPY_BRIDGE_MIN_OUTPUT_ELEMENTS or channels > 1 or not is_uint8
    if new_depth == depth and grows_hw:
        return not (
            channel_last
            and channels >= _RESIZE3D_TORCH_NUMPY_BRIDGE_MANY_CHANNELS
            and not is_uint8
            and volume.numel() > _RESIZE3D_TORCH_NUMPY_BRIDGE_CHANNEL_LAST_XY_UP_MAX_ELEMENTS
        )
    if new_depth == depth and new_height < height and new_width < width:
        return channels == 1 or (channel_last and volume.numel() >= _RESIZE3D_TORCH_NUMPY_BRIDGE_XY_DOWN_MIN_ELEMENTS)
    if is_uint8 and (new_height, new_width) == (height, width):
        return channels * new_depth * height * width >= _RESIZE3D_TORCH_NUMPY_BRIDGE_UINT8_Z_MIN_OUTPUT_ELEMENTS
    return False


def _resize3d_torch_via_numpy(
    volume: torch.Tensor,
    size: tuple[int, int, int],
    interpolation: int,
) -> torch.Tensor:
    """Bridge a prevalidated CPU CDHW Tensor through the faster benchmark-routed DHWC CPU path."""
    numpy_volume = tensor_to_numpy_channel_last(volume, "CDHW")
    restore_half = volume.dtype == torch.float16
    if restore_half:
        numpy_volume = _cast_float_numpy(numpy_volume, np.float32)
    resized = _resize3d_numpy(numpy_volume, size, interpolation, antialias=False)
    if restore_half:
        resized = _cast_float_numpy(resized, np.float16)
    return numpy_to_tensor_layout(resized, "CDHW")


def _resize3d_torch_cpu(
    volume: torch.Tensor,
    size: tuple[int, int, int],
    interpolation: int,
) -> torch.Tensor:
    """Resize one CPU CDHW tensor with native Torch interpolation and no autograd graph."""
    with torch.no_grad():
        if interpolation == cv2.INTER_NEAREST:
            result = torch_f.interpolate(volume.unsqueeze(0), size=size, mode="nearest")
            return result.squeeze(0)

        # upstream: pytorch/pytorch#191907 (open; PR #193017 closed unmerged): remove the uint8 widening when CPU
        # trilinear accepts uint8.
        working_volume = volume if volume.dtype in (torch.float16, torch.float32) else volume.to(torch.float32)
        result = torch_f.interpolate(working_volume.unsqueeze(0), size=size, mode="trilinear", align_corners=False)
        if volume.dtype == torch.uint8:
            result = torch.minimum(result + 0.5, result.new_tensor(255)).to(torch.uint8)
        return result.squeeze(0)


# Pixel byte sizes `cv2.transpose` moves as one unit.
_OPENCV_TRANSPOSE_PIXEL_BYTES = frozenset({1, 2, 3, 4, 6, 8, 12, 16, 24, 32})


def _write_resize3d_result(result: np.ndarray, out: np.ndarray) -> None:
    """Copy a DHWC result into `out`, with OpenCV block kernels for the transposed views the resize routes return."""
    # An identity resize passes the input itself, which may overlap `out`; only `np.copyto` reads it before writing.
    if not result.flags.c_contiguous and out.flags.c_contiguous and not np.may_share_memory(result, out):
        depth, height, width, channels = out.shape
        source = result.view(np.uint16) if result.dtype == np.float16 else result
        target = out.view(np.uint16) if out.dtype == np.float16 else out
        # `(H, W, D, C)` order; contiguity is checked before flattening, so no reshape can copy the volume.
        interleaved = source.transpose(1, 2, 0, 3)
        if interleaved.flags.c_contiguous and channels * out.itemsize in _OPENCV_TRANSPOSE_PIXEL_BYTES:
            columns = interleaved.reshape(height * width, depth, channels)
            cv2.transpose(columns, dst=target.reshape(depth, height * width, channels))
            return
        planes = [source[..., channel] for channel in range(channels)]
        if channels <= _MAX_OPENCV_CHANNELS and all(plane.flags.c_contiguous for plane in planes):
            rows = [plane.reshape(depth * height, width) for plane in planes]
            cv2.merge(rows, dst=target.reshape(depth * height, width, channels))
            return
    np.copyto(out, result)


@overload
def resize3d(
    volume: ArrayT,
    size: tuple[int, int, int],
    interpolation: int = cv2.INTER_LINEAR,
    antialias: bool = False,
    *,
    out: ArrayT | None = None,
) -> ArrayT: ...


@overload
def resize3d(
    volume: torch.Tensor,
    size: tuple[int, int, int],
    interpolation: int = cv2.INTER_LINEAR,
    antialias: bool = False,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor: ...


def resize3d(
    volume: np.ndarray | torch.Tensor,
    size: tuple[int, int, int],
    interpolation: int = cv2.INTER_LINEAR,
    antialias: bool = False,
    *,
    out: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | torch.Tensor:
    """Resize one volume along its depth, height, and width axes.

    NumPy input uses channel-last ``(D, H, W, C)`` layout. Torch input uses channel-first
    ``(C, D, H, W)`` layout. AlbumentationsX validates the input layout, spatial dimensions, output size,
    device, and autograd state before calling this primitive. The container, dtype, and channel count are preserved
    for uint8, float16, and float32 inputs.
    NumPy nearest resizes that change depth alone, or change depth together with both H and W in the same direction,
    gather the source voxels with one ``np.take`` per axis where that is faster than OpenCV; other regions keep the
    OpenCV routes. Contiguous float16/float32 linear resizes to depth one
    use only the central depth slices from 4,096 input elements when antialiasing is disabled.
    Linear float32 resizes to depth one that also change H/W use the Torch route at every size.
    uint8 linear resizes that change only H/W, or grow depth while shrinking H and W, resize each plane with OpenCV;
    those routes are within four levels of the float reference (one- and four-channel planes reach three to four,
    other channel counts one or two).
    Linear Tensor resize uses the benchmark-selected NumPy/OpenCV CPU route when it enlarges all three spatial axes
    (below 10,000 output elements only for multichannel or float inputs), when it enlarges H and W with depth unchanged,
    when it shrinks H and W of single-channel or large channel-last-stored volumes with depth unchanged, and for uint8
    depth-only resizes of at least 131,072 output elements. Float16 bridge inputs widen to float32 and round back once.
    Its float32 output is within ``rtol=2e-4``, ``atol=3e-5`` of native Torch interpolation; uint8 differs by at most
    one value.
    Other Tensor regions use native Torch interpolation, including the CPU float16 kernel.

    Args:
        volume: Prevalidated NumPy ``DHWC`` array or Torch ``CDHW`` tensor with uint8, float16, or float32 data.
        size: Prevalidated output ``(depth, height, width)``.
        interpolation: ``cv2.INTER_LINEAR`` or ``cv2.INTER_NEAREST``.
        antialias: For NumPy linear interpolation, use ``INTER_AREA`` on shrinking axes. The caller must pass
            ``False`` for the Torch contract because Torch does not support antialiased trilinear interpolation.
        out: Optional caller-owned output in the input container, with the input dtype and the output shape. The
            result is written there and `out` is returned. A C-contiguous NumPy ``out`` receives the transposed
            results of most routes through OpenCV block kernels, much faster than copying the returned view.

    Returns:
        Resized volume in the same container and layout as ``volume``, or ``out``. Without ``out``, an identity
        resize returns ``volume`` itself.
    """
    result = _resize3d(volume, size, interpolation, antialias)
    if out is None:
        return result
    if isinstance(out, torch.Tensor):
        out.copy_(cast("torch.Tensor", result))
    else:
        _write_resize3d_result(cast("np.ndarray", result), out)
    return out


def _resize3d(
    volume: np.ndarray | torch.Tensor,
    size: tuple[int, int, int],
    interpolation: int,
    antialias: bool,
) -> np.ndarray | torch.Tensor:
    """Run the measured route for one volume and return its result in whatever strides the route produces."""
    if isinstance(volume, np.ndarray):
        if volume.shape[:3] == size:
            return volume
        if interpolation == cv2.INTER_NEAREST and not antialias and _can_resize3d_numpy_nearest_take(volume, size):
            return _resize3d_numpy_nearest_take(volume, size)
        if (
            size[0] == 1
            and volume.dtype == np.float16
            and volume.shape[0] != 1
            and volume.size >= _RESIZE3D_DEPTH_ONE_MIN_ELEMENTS
            and interpolation == cv2.INTER_LINEAR
            and not antialias
        ):
            return _resize3d_numpy_linear_depth_one(volume, size)
        if volume.dtype == np.float16:
            if interpolation == cv2.INTER_NEAREST and not antialias:
                return _resize3d_numpy(volume.view(np.uint16), size, interpolation, antialias).view(np.float16)
            float32_volume = _cast_float_numpy(volume, np.float32)
            result = _resize3d_numpy(float32_volume, size, interpolation, antialias)
            return _cast_float_numpy(result, np.float16)
        return _resize3d_numpy(volume, size, interpolation, antialias)

    if tuple(volume.shape[1:]) == size:
        return volume
    if _should_resize3d_torch_use_numpy_route(volume, size, interpolation):
        return _resize3d_torch_via_numpy(volume, size, interpolation)
    return _resize3d_torch_cpu(volume, size, interpolation)
