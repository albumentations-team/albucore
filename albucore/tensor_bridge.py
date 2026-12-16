"""Storage and layout conversion between NumPy arrays and CPU Tensors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast, overload

import cv2
import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Callable

from albucore._types import TensorLayout
from albucore.memory_layout import block_copy, c_order_copy
from albucore.utils import _LINUX_X86_64, _MACOS_ARM64

__all__ = [
    "TensorLayout",
    "numpy_to_tensor_layout",
    "numpy_to_tensor_storage",
    "tensor_to_numpy_channel_last",
    "tensor_to_numpy_storage",
]

# upstream: pytorch/pytorch#209550 (open): when closed, re-measure the thresholds of the channel-plane routes.
# Pixel counts are per image plane, except `_MIN_*_DENSE_*`, which count all pixels of a contiguous array.
_MIN_SPLIT_PIXELS = 8192
_MIN_LINUX_UINT8_DENSE_SPLIT_PIXELS = 6144
_MIN_MACOS_DENSE_SPLIT_PIXELS = 4096
# Five or more channels go through `cv2.mixChannels`, which needs larger arrays than `cv2.split`.
_MIN_LINUX_DENSE_MIX_PIXELS = 32_768
_MIN_LINUX_UINT8_DENSE_MIX_PIXELS = 20_480
_MIN_MACOS_DENSE_MIX_PIXELS = 9216
_MIN_LINUX_STRIDED_MIX_BYTES = 1 << 20
_MIN_LINUX_TRANSPOSED_MIX_PLANE_BYTES = 250_000
_MIN_LINUX_TRANSPOSED_MIX_PIXELS = 150_000
# The largest channel count OpenCV 5 accepts in one array.
_MAX_SPLIT_CHANNELS = 128
_FEW_CHANNELS = 4
_RGB_CHANNELS = 3
_TWO_CHANNELS = 2
_FLOAT32_BYTES = 4
# Linux x86_64 thresholds for padded or mirrored views of two to four channels.
_MIN_LINUX_UINT8_STRIDED_PIXELS = 16_000
_MIN_LINUX_UINT8_PAIR_STRIDED_PIXELS = 20_000
_MIN_LINUX_STRIDED_PIXELS = 32_000
_MIN_LINUX_TRANSPOSED_UINT8_PIXELS = 30_000
_MIN_LINUX_TRANSPOSED_HALF_PIXELS = 40_000
_MIN_LINUX_TRANSPOSED_RGB_HALF_PIXELS = 100_000
_MIN_LINUX_TRANSPOSED_FLOAT_PIXELS = 150_000
_MIN_LINUX_TRANSPOSED_FOUR_CHANNEL_PIXELS = 16_000
_MIN_LINUX_PLANE_TRANSPOSE_PIXELS = 40_000
_MAX_LINUX_PLANE_TRANSPOSE_PIXELS = 150_000
_MIN_LINUX_ALIGNED_SPLIT_PIXELS = 190_000
_MIN_LINUX_LARGE_HALF_NUMPY_PIXELS = 180_000
_MAX_LINUX_PADDED_TRANSPOSE_NUMPY_PIXELS = 600_000
_MIN_LINUX_HALF_ROTATED_NUMPY_PIXELS = 80_000
# `cv2.split` uses non-temporal stores when every output plane starts at the same offset from a 32-byte boundary.
_STREAMING_ALIGNMENT = 32
_CACHE_LINE_BYTES = 64
_MIN_STRIDED_PIXELS = 4096
# macOS ARM64 thresholds for padded, mirrored and transposed views.
_MIN_MACOS_STRIDED_MIX_PIXELS = 10_000
_MIN_MACOS_TRANSPOSED_FLOAT_PIXELS = 10_000
_MIN_MACOS_TRANSPOSED_MIX_PIXELS = 14_000
_MIN_MACOS_ROW_FLIPPED_FLOAT32_PIXELS = 100_000
_MIN_MACOS_COPY_SPLIT_PIXELS = 200_000
_MIN_MACOS_UINT8_PAIR_COPY_SPLIT_PIXELS = 500_000
# Other platforms copy mirrored or transposed pixels before NumPy's channel-first copy from these sizes.
_MIN_COPY_FIRST_PIXELS = 8192
# One-channel mirrored planes: `cv2.flip` beats NumPy from these element counts.
_MIN_FLIP_PIXELS = 16_384 if _LINUX_X86_64 else 4096
_MIN_HALF_FLIP_PIXELS = 32_768
_HWC_DIMENSIONS = 3
_OPENCV_INT_MAX = 2**31 - 1
_OPENCV_COPY_DTYPES = frozenset(
    np.dtype(dtype) for dtype in (np.uint8, np.uint16, np.int16, np.int32, np.float16, np.float32)
)
_OPENCV_FLIP_DTYPES = _OPENCV_COPY_DTYPES | {np.dtype(np.int64)}

_TENSOR_TO_CHANNEL_LAST: dict[TensorLayout, tuple[int, ...]] = {
    "CHW": (1, 2, 0),
    "NCHW": (0, 2, 3, 1),
    "CDHW": (1, 2, 3, 0),
    "NCDHW": (0, 2, 3, 4, 1),
}
_CHANNEL_LAST_TO_TENSOR: dict[TensorLayout, tuple[int, ...]] = {
    "CHW": (2, 0, 1),
    "NCHW": (0, 3, 1, 2),
    "CDHW": (3, 0, 1, 2),
    "NCDHW": (0, 4, 1, 2, 3),
}


def tensor_to_numpy_channel_last(image: torch.Tensor, layout: TensorLayout | None) -> np.ndarray:
    """Move the channel axis of a CPU Tensor to the end as a NumPy view.

    Args:
        image: A CPU Tensor compatible with `Tensor.numpy()`, such as uint8, float16, or float32.
        layout: The input's explicit CHW, NCHW, CDHW, or NCDHW layout.

    Returns:
        A NumPy array with the same dtype and shared storage in channel-last order.

    Examples:
        >>> tensor_to_numpy_channel_last(torch.zeros((3, 5, 7)), "CHW").shape
        (5, 7, 3)
    """
    if layout is None:
        msg = "Tensor image calls require an explicit layout."
        raise TypeError(msg)
    return image.numpy().transpose(_TENSOR_TO_CHANNEL_LAST[layout])


def tensor_to_numpy_storage(tensor: torch.Tensor) -> np.ndarray:
    """Expose a CPU Tensor's storage without moving its axes.

    Args:
        tensor: A CPU Tensor compatible with `Tensor.numpy()`, such as int64 labels.

    Returns:
        A NumPy view with the same shape and dtype. The conversion does not copy data.

    Examples:
        >>> tensor_to_numpy_storage(torch.arange(4)).shape
        (4,)
    """
    return tensor.numpy()


def tensor_operand_to_numpy(value: Any, layout: TensorLayout | None) -> Any:
    """Convert a Tensor scalar, vector, or image operand to a NumPy value or view."""
    if not isinstance(value, torch.Tensor):
        return value
    if value.ndim == 0:
        return value.item()
    if value.ndim >= 3:
        return tensor_to_numpy_channel_last(value, layout)
    return tensor_to_numpy_storage(value)


def numpy_to_tensor_layout(
    array: np.ndarray,
    layout: TensorLayout,
    *,
    contiguous: bool = False,
) -> torch.Tensor:
    """Expose a channel-last NumPy array as a CPU Tensor in the declared layout.

    Args:
        array: An array with an explicit trailing channel axis and a dtype accepted by
            `torch.from_numpy`, such as uint8, float16, or float32.
        layout: The output layout, CHW for HWC, NCHW for NHWC, CDHW for DHWC,
            or NCDHW for NDHWC.
        contiguous: Require a dense channel-first result. The default permits strided views.

    Returns:
        A CPU Tensor with the input dtype in native byte order. Compatible writable storage
        is shared. If a dense layout requires a copy, eligible interleaved inputs are written
        directly into the final channel planes. Mirrored or transposed views that cannot be split
        directly are copied with block kernels first, so callers can pass the view as is.

    Examples:
        >>> numpy_to_tensor_layout(np.zeros((5, 7, 3), dtype=np.uint8), "CHW", contiguous=True).shape
        torch.Size([3, 5, 7])
    """
    axes = _CHANNEL_LAST_TO_TENSOR[layout]
    channel_first = array.transpose(axes)
    if not contiguous:
        return numpy_to_tensor_storage(channel_first)
    if channel_first.flags.c_contiguous:
        return numpy_to_tensor_storage(channel_first, contiguous=True)
    channels = array.shape[-1]
    route = _plane_route(array, channels)
    if route is not None:
        return torch.from_numpy(route(array, channel_first.shape, batched=layout in ("NCHW", "NCDHW")))
    dense = _copy_before_split(array)
    if dense is not None:
        return numpy_to_tensor_layout(dense, layout, contiguous=True)
    if channel_first.strides[-1] == -channel_first.itemsize:
        return torch.from_numpy(_contiguous_storage(channel_first))
    dtype = channel_first.dtype
    return torch.from_numpy(
        np.ascontiguousarray(channel_first, dtype=dtype if dtype.isnative else dtype.newbyteorder("=")),
    )


def _copy_before_split(array: np.ndarray) -> np.ndarray | None:
    """Copy a view that no plane route takes to channel-last C order where that beats NumPy's channel-first copy."""
    channels = array.shape[-1]
    if array.flags.c_contiguous:
        return None
    # One channel needs no second pass, and `_contiguous_storage` flips a dense mirrored plane with less overhead.
    if channels == 1:
        mirrored_dense = (
            array.strides[-2] == -array.itemsize
            and array.dtype in _OPENCV_FLIP_DTYPES
            and array[..., ::-1, :].flags.c_contiguous
        )
        return None if mirrored_dense else block_copy(array)
    if _MACOS_ARM64 or _LINUX_X86_64 or channels > _FEW_CHANNELS or array.dtype not in _OPENCV_COPY_DTYPES:
        return None
    pixels = array.size // channels
    large = pixels >= _MIN_COPY_FIRST_PIXELS * (2 if array.itemsize == _FLOAT32_BYTES else 1)
    return block_copy(array) if large else None


def numpy_to_tensor_storage(array: np.ndarray, *, contiguous: bool = False) -> torch.Tensor:
    """Wrap a NumPy array as a CPU Tensor, preserving its axes and dtype.

    Args:
        array: An array of any rank with a dtype accepted by `torch.from_numpy`, such as
            uint8, float16, float32, or integer label dtypes such as int64.
        contiguous: Require C-contiguous storage. The default permits strided views and
            preserves memory order if a copy is needed.

    Returns:
        A CPU Tensor backed by writable native-order storage. Compatible arrays share storage.
        Tensor-backed views, including empty views, retain the original Tensor storage when
        their dtype, offset, and strides fit that storage. Read-only arrays, foreign byte order,
        and incompatible views require a copy.

    Examples:
        >>> numpy_to_tensor_storage(np.arange(4, dtype=np.int64)[::-1]).tolist()
        [3, 2, 1, 0]
    """
    if contiguous:
        array = _contiguous_storage(array)
    elif not array.flags.writeable or not array.dtype.isnative or (array.ndim and min(array.strides) < 0):
        array = np.array(array, dtype=array.dtype.newbyteorder("="), copy=True, order="K")
    try:
        result = torch.from_numpy(array)
    except ValueError:
        if all(stride % array.itemsize == 0 for stride in array.strides):
            raise
        return torch.from_numpy(array.copy(order="C" if contiguous else "K"))

    base = array.base
    owner = _tensor_owner(base) if base is not None else None
    if owner is None:
        return result

    if result.dtype == owner.dtype:
        if not array.size and not owner.numel():
            # NumPy supplies its own placeholder address when PyTorch exports an empty tensor.
            return owner.as_strided(result.shape, result.stride())
        storage = owner.untyped_storage()
        view_storage = result.untyped_storage()
        byte_offset = view_storage.data_ptr() - storage.data_ptr()
        if 0 <= byte_offset <= storage.nbytes() - view_storage.nbytes() and byte_offset % array.itemsize == 0:
            return owner.as_strided(result.shape, result.stride(), byte_offset // array.itemsize)
    return torch.from_numpy(array.copy(order="C" if contiguous else "K"))


def _tensor_owner(base: object) -> torch.Tensor | None:
    while base is not None:
        if isinstance(base, np.ndarray):
            base = base.base
        elif isinstance(base, memoryview):
            base = base.obj
        elif isinstance(base, torch.Tensor):
            return base
        elif (
            type(base).__name__ == "DummyArray"
            and isinstance(module := type(base).__module__, str)
            and module.startswith("numpy.lib.")
        ):
            # NumPy's stride tricks put a wrapper between the view and its array.
            base = getattr(base, "base", None)
        else:
            break
    return None


# upstream: none; the uint16 views feed cv2.split, cv2.mixChannels, cv2.flip and cv2.transpose, which have no CV_16F
# Issue yet; #30216, #30366 and #30360 do not remove them.
def _opencv_storage(array: np.ndarray) -> np.ndarray:
    # OpenCV's integer kernels copy float16 bit patterns without converting their values.
    return array.view(np.uint16) if array.dtype == np.float16 else array


def _interleaved_rows(array: np.ndarray) -> bool:
    pixel_bytes = array.shape[-1] * array.itemsize
    row_stride, pixel_stride, channel_stride = array.strides[-3:]
    return (
        channel_stride == array.itemsize
        and abs(pixel_stride) == pixel_bytes
        and abs(row_stride) >= array.shape[-2] * pixel_bytes
        and row_stride % array.itemsize == 0
    )


def _plane_route(array: np.ndarray, channels: int) -> Callable[..., np.ndarray] | None:
    """Pick the measured fastest way to write the channel planes of an array, or None for NumPy's copy.

    Every route takes `(array, channel_first_shape, batched=...)` and returns a new C-contiguous array.
    """
    if (
        not 2 <= channels <= _MAX_SPLIT_CHANNELS
        or not (_MACOS_ARM64 or _LINUX_X86_64)
        or array.dtype not in _OPENCV_COPY_DTYPES
        or not array.flags.aligned
        or array.size > _OPENCV_INT_MAX
    ):
        return None
    if array.flags.c_contiguous:
        return _split_channel_last if array.size >= _min_dense_split_pixels(array, channels) * channels else None
    height, width = array.shape[-3:-1]
    # No route beats NumPy for a few channels of a small strided view, so it skips the stride checks.
    if channels <= _FEW_CHANNELS and height * width <= _MIN_STRIDED_PIXELS:
        return None
    transposed = abs(array.strides[-3]) < abs(array.strides[-2])
    if not _interleaved_rows(array.swapaxes(-3, -2) if transposed else array):
        return None
    if _LINUX_X86_64:
        return _linux_strided_route(array, channels, height * width, transposed=transposed)
    return _macos_strided_route(array, channels, height * width, transposed=transposed)


def _min_dense_split_pixels(array: np.ndarray, channels: int) -> int:
    uint8 = array.itemsize == 1
    if channels <= _FEW_CHANNELS:
        if _MACOS_ARM64:
            return _MIN_MACOS_DENSE_SPLIT_PIXELS
        return _MIN_LINUX_UINT8_DENSE_SPLIT_PIXELS if uint8 else _MIN_SPLIT_PIXELS
    if _MACOS_ARM64:
        return _MIN_MACOS_DENSE_MIX_PIXELS
    return _MIN_LINUX_UINT8_DENSE_MIX_PIXELS if uint8 else _MIN_LINUX_DENSE_MIX_PIXELS


def _macos_strided_route(
    array: np.ndarray,
    channels: int,
    pixels: int,
    *,
    transposed: bool,
) -> Callable[..., np.ndarray] | None:
    if pixels <= _MIN_STRIDED_PIXELS:
        return None
    if not transposed:
        too_small = channels > _FEW_CHANNELS and pixels < _MIN_MACOS_STRIDED_MIX_PIXELS
        return None if too_small else _split_channel_last
    itemsize = array.itemsize
    if itemsize > 1 and pixels < _MIN_MACOS_TRANSPOSED_FLOAT_PIXELS:
        return None
    # NumPy rotates float32 faster at these sizes, except four channels, whose pixels OpenCV moves as one unit.
    row_flipped_float32 = itemsize == _FLOAT32_BYTES and array.strides[-3] < 0 and channels != _FEW_CHANNELS
    if row_flipped_float32 and pixels < _MIN_MACOS_ROW_FLIPPED_FLOAT32_PIXELS:
        return None
    if channels > _FEW_CHANNELS:
        return _transpose_channel_planes if pixels >= _MIN_MACOS_TRANSPOSED_MIX_PIXELS else None
    minimum = _MIN_MACOS_COPY_SPLIT_PIXELS
    if channels == _FEW_CHANNELS:
        # `cv2.transpose` moves a four-channel pixel as one unit, so copying first is never slower.
        minimum = 0
    elif itemsize == 1 and channels == _TWO_CHANNELS:
        minimum = _MIN_MACOS_UINT8_PAIR_COPY_SPLIT_PIXELS
    return _copy_then_split if pixels >= minimum else _transpose_channel_planes


def _linux_strided_route(
    array: np.ndarray,
    channels: int,
    pixels: int,
    *,
    transposed: bool,
) -> Callable[..., np.ndarray] | None:
    if transposed and _numpy_takes_padded_transpose(array, channels, pixels):
        return None
    if channels > _FEW_CHANNELS:
        return _linux_mix_route(array, channels, pixels, transposed=transposed)
    # Planes that start at different offsets from a 32-byte boundary are never written with non-temporal stores.
    co_aligned = pixels * array.itemsize % _STREAMING_ALIGNMENT == 0
    if transposed:
        return _linux_transposed_route(array.itemsize, channels, pixels, co_aligned=co_aligned)
    return _linux_upright_route(array, channels, pixels, co_aligned=co_aligned)


def _linux_mix_route(
    array: np.ndarray,
    channels: int,
    pixels: int,
    *,
    transposed: bool,
) -> Callable[..., np.ndarray] | None:
    itemsize = array.itemsize
    nbytes = pixels * channels * itemsize
    if transposed:
        large = pixels >= _MIN_LINUX_TRANSPOSED_MIX_PIXELS
        large = large and pixels * itemsize >= _MIN_LINUX_TRANSPOSED_MIX_PLANE_BYTES
        return _transpose_channel_planes if large and nbytes >= _MIN_LINUX_STRIDED_MIX_BYTES else None
    # NumPy reads mirrored float32 rows faster than splitting and flipping them until the array is twice as large.
    mirrored_float32 = itemsize == _FLOAT32_BYTES and (array.strides[-3] < 0 or array.strides[-2] < 0)
    minimum = _MIN_LINUX_STRIDED_MIX_BYTES * (2 if mirrored_float32 else 1)
    return _split_channel_last if nbytes >= minimum else None


def _numpy_takes_padded_transpose(array: np.ndarray, channels: int, pixels: int) -> bool:
    """Whether NumPy's copy beats every split of a large transposed crop with 16- or 32-bit samples."""
    if array.itemsize == 1 or pixels < _MIN_LINUX_LARGE_HALF_NUMPY_PIXELS:
        return False
    if abs(array.strides[-2]) <= array.shape[-3] * array.shape[-1] * array.itemsize:
        return False
    if channels == _FEW_CHANNELS + 1:
        return True
    pair = channels == _TWO_CHANNELS and array.itemsize == _FLOAT32_BYTES
    return (pair or channels == _RGB_CHANNELS) and pixels < _MAX_LINUX_PADDED_TRANSPOSE_NUMPY_PIXELS


def _linux_transposed_route(
    itemsize: int,
    channels: int,
    pixels: int,
    *,
    co_aligned: bool,
) -> Callable[..., np.ndarray] | None:
    if itemsize == _FLOAT32_BYTES:
        minimum = _MIN_LINUX_TRANSPOSED_FLOAT_PIXELS
    elif itemsize == 1:
        four = channels == _FEW_CHANNELS
        minimum = _MIN_LINUX_TRANSPOSED_FOUR_CHANNEL_PIXELS if four else _MIN_LINUX_TRANSPOSED_UINT8_PIXELS
    else:
        rgb = channels == _RGB_CHANNELS
        minimum = _MIN_LINUX_TRANSPOSED_RGB_HALF_PIXELS if rgb else _MIN_LINUX_TRANSPOSED_HALF_PIXELS
    if pixels < minimum:
        return None
    if (
        itemsize == 1
        and not co_aligned
        and channels < _FEW_CHANNELS
        and _MIN_LINUX_PLANE_TRANSPOSE_PIXELS <= pixels < _MAX_LINUX_PLANE_TRANSPOSE_PIXELS
    ):
        return _transpose_channel_planes
    return _copy_then_split


def _linux_upright_route(
    array: np.ndarray,
    channels: int,
    pixels: int,
    *,
    co_aligned: bool,
) -> Callable[..., np.ndarray] | None:
    itemsize = array.itemsize
    row_stride, pixel_stride = array.strides[-3], array.strides[-2]
    padded = abs(row_stride) > array.shape[-2] * abs(pixel_stride)
    # Flipping float32 planes, or splitting a dense float32 view, does not beat NumPy's copy.
    if itemsize == _FLOAT32_BYTES and (pixel_stride < 0 or not padded):
        return None
    minimum = _MIN_LINUX_STRIDED_PIXELS
    if itemsize == 1:
        mirrored_pair = channels == _TWO_CHANNELS and pixel_stride < 0
        minimum = _MIN_LINUX_UINT8_PAIR_STRIDED_PIXELS if mirrored_pair else _MIN_LINUX_UINT8_STRIDED_PIXELS
    if pixels < minimum:
        return None
    if not co_aligned:
        # Splitting mirrored four-channel rows and flipping the planes is slower than splitting a mirrored copy.
        return _copy_then_split if channels == _FEW_CHANNELS and pixel_stride < 0 else _split_channel_last
    # upstream: https://github.com/opencv/opencv/issues/31694, fixed by https://github.com/opencv/opencv/pull/31696
    # Non-temporal stores of short padded rows are slow unless the planes start on a cache line, so smaller views are
    # copied to dense rows first.
    if padded and row_stride > 0 and pixel_stride > 0 and pixels >= _MIN_LINUX_ALIGNED_SPLIT_PIXELS:
        return _split_into_aligned_planes
    # Copying padded float32 rows first gains nothing below the aligned-split size, and NumPy mirrors large
    # dense three-channel fp16 faster than a mirrored copy and split.
    large_half_mirror = itemsize > 1 and pixel_stride < 0 and not padded and channels == _RGB_CHANNELS
    numpy_minimum = _MIN_LINUX_HALF_ROTATED_NUMPY_PIXELS if row_stride < 0 else _MIN_LINUX_LARGE_HALF_NUMPY_PIXELS
    large_half_mirror = large_half_mirror and pixels >= numpy_minimum
    if large_half_mirror or (itemsize == _FLOAT32_BYTES and pixels < _MIN_LINUX_ALIGNED_SPLIT_PIXELS):
        return None
    return _copy_then_split


def _copy_then_split(array: np.ndarray, shape: tuple[int, ...], *, batched: bool) -> np.ndarray:
    return _split_channel_last(c_order_copy(array), shape, batched=batched)


def _split_into_aligned_planes(array: np.ndarray, shape: tuple[int, ...], *, batched: bool) -> np.ndarray:
    nbytes = array.size * array.itemsize
    storage = np.empty(nbytes + _CACHE_LINE_BYTES - 1, dtype=np.uint8)
    start = -storage.ctypes.data % _CACHE_LINE_BYTES
    output = storage[start : start + nbytes].view(array.dtype).reshape(shape)
    return _split_channel_last(array, shape, batched=batched, output=output)


def _transpose_channel_planes(array: np.ndarray, shape: tuple[int, ...], *, batched: bool) -> np.ndarray:
    """Split a transposed view along its dense rows, then transpose each plane with a block kernel."""
    height, width = shape[-2:]
    swapped = _split_channel_last(array.swapaxes(-3, -2), (*shape[:-2], width, height), batched=batched)
    output = np.empty(shape, dtype=array.dtype)
    sources = _opencv_storage(swapped).reshape(-1, width, height)
    for source, plane in zip(sources, _opencv_storage(output).reshape(-1, height, width), strict=True):
        cv2.transpose(source, dst=plane)
    return output


def _split_channel_last(
    array: np.ndarray,
    shape: tuple[int, ...],
    *,
    batched: bool,
    output: np.ndarray | None = None,
) -> np.ndarray:
    channels = array.shape[-1]
    if output is None:
        output = np.empty(shape, dtype=array.dtype)
    source = _opencv_storage(array)
    planes = _opencv_storage(output)
    mapping = (
        [index for channel in range(channels) for index in (channel, channel)] if channels > _FEW_CHANNELS else None
    )
    if array.flags.c_contiguous:
        count = array.shape[0] if batched else 1
        source = source.reshape(count, -1, channels)
        planes = planes.reshape(count, channels, -1)
        _write_channel_planes(source, [planes[:, channel] for channel in range(channels)], mapping)
        return output

    reverse_rows = source.strides[-3] < 0
    reverse_cols = source.strides[-2] < 0
    source = source[..., :: -1 if reverse_rows else 1, :: -1 if reverse_cols else 1, :]
    if source.ndim == _HWC_DIMENSIONS:
        _write_channel_planes(source, list(planes), mapping)
    else:
        destinations = np.moveaxis(planes, 1 if batched else 0, -3)
        for index in np.ndindex(source.shape[:-3]):
            _write_channel_planes(source[index], list(destinations[index]), mapping)
    if reverse_rows:
        for plane in planes.reshape(-1, *planes.shape[-2:]):
            cv2.flip(plane, -1 if reverse_cols else 0, dst=plane)
    elif reverse_cols:
        rows = planes.reshape(-1, planes.shape[-1])
        cv2.flip(rows, 1, dst=rows)
    return output


def _write_channel_planes(source: np.ndarray, planes: list[np.ndarray], mapping: list[int] | None) -> None:
    if mapping is None:
        cv2.split(source, planes)
    else:
        cv2.mixChannels([source], planes, mapping)


def _contiguous_storage(array: np.ndarray) -> np.ndarray:
    dtype = array.dtype if array.dtype.isnative else array.dtype.newbyteorder("=")
    if array.flags.c_contiguous:
        if array.flags.writeable and dtype == array.dtype and (not array.ndim or min(array.strides) >= 0):
            return array
        return np.array(array, dtype=dtype, order="C", copy=True)

    if (
        array.ndim >= 2
        and array.strides[-1] == -array.itemsize
        and _MIN_FLIP_PIXELS <= array.size <= _OPENCV_INT_MAX
        and array.dtype in _OPENCV_FLIP_DTYPES
        and array.flags.aligned
    ):
        source = _opencv_storage(array[..., ::-1])
        if source.dtype == np.int64:
            # flip also supports 64-bit floats as opaque 8-byte samples.
            source = source.view(np.float64)
        if source.flags.c_contiguous:
            source = source.reshape(-1, array.shape[-1])
            flipped = cast("np.ndarray", cv2.flip(source, 1))
            return flipped.view(array.dtype).reshape(array.shape)
        if (
            source.ndim == 2
            and source.strides[0] >= source.shape[-1] * source.itemsize
            and source.strides[0] % source.itemsize == 0
        ):
            flipped = cast("np.ndarray", cv2.flip(source, 1))
            return flipped.view(array.dtype)
        if (
            source.itemsize < 4
            and source.strides[-2] < 0
            and -source.strides[-2] >= source.shape[-1] * source.itemsize
            and source.strides[-2] % source.itemsize == 0
            and source.shape[-2] * source.shape[-1] >= _MIN_HALF_FLIP_PIXELS
        ):
            output = np.empty(array.shape, dtype=source.dtype)
            source = source[..., ::-1, :]
            for index in np.ndindex(source.shape[:-2]):
                cv2.flip(source[index], -1, dst=output[index])
            return output.view(array.dtype)
    copy = block_copy(array)
    return np.ascontiguousarray(array, dtype=dtype) if copy is None else copy


def dispatch_tensor_image(
    image: torch.Tensor,
    layout: TensorLayout | None,
    numpy_router: Callable[..., Any],
    /,
    *args: Any,
    **kwargs: Any,
) -> torch.Tensor:
    """Call an existing channel-last router and restore an image result to the input layout."""
    image_view = tensor_to_numpy_channel_last(image, layout)
    dst_view = kwargs.get("dst")
    has_batch_dst = (
        isinstance(dst_view, np.ndarray)
        and dst_view.ndim == image_view.ndim
        and dst_view.shape[0] == image_view.shape[0]
    )
    if layout in ("NCHW", "NCDHW"):
        batch_sources = []
        batch_results = []
        batch_dsts = []
        for index, image_item in enumerate(image_view):
            batch_sources.append(image_item)
            item_args = tuple(
                value[index]
                if isinstance(value, np.ndarray)
                and value.ndim == image_view.ndim
                and value.shape[0] == image_view.shape[0]
                else value
                for value in args
            )
            item_kwargs = {
                name: value[index]
                if isinstance(value, np.ndarray)
                and value.ndim == image_view.ndim
                and value.shape[0] == image_view.shape[0]
                else value
                for name, value in kwargs.items()
            }
            item_result = numpy_router(image_item, *item_args, **item_kwargs)
            batch_results.append(item_result)
            if has_batch_dst:
                batch_dsts.append(item_kwargs["dst"])
        if len(batch_results) == 0:
            empty_result = numpy_router(image_view, *args, **kwargs)
            if isinstance(dst_view, np.ndarray) and empty_result is dst_view:
                return image
            return numpy_to_tensor_layout(empty_result, layout)
        if has_batch_dst and all(
            result is item_dst for result, item_dst in zip(batch_results, batch_dsts, strict=True)
        ):
            return image
        if all(
            result is source
            or (
                isinstance(result, np.ndarray)
                and result.shape == source.shape
                and result.dtype == source.dtype
                and result.strides == source.strides
                and result.__array_interface__["data"][0] == source.__array_interface__["data"][0]
            )
            for result, source in zip(batch_results, batch_sources, strict=True)
        ):
            return image
        result = np.stack(batch_results)
    else:
        result = numpy_router(image_view, *args, **kwargs)
    if result is image_view or (isinstance(dst_view, np.ndarray) and result is dst_view):
        return image
    return numpy_to_tensor_layout(result, cast("TensorLayout", layout))


def _tensor_reduction_axes_to_numpy(axis: Any, layout: TensorLayout) -> Any:
    if axis is None or isinstance(axis, str):
        return axis
    channel_last_axes = _CHANNEL_LAST_TO_TENSOR[layout]
    rank = len(channel_last_axes)
    tensor_axes = (axis,) if isinstance(axis, int) else tuple(axis)
    return tuple(channel_last_axes[int(tensor_axis) % rank] for tensor_axis in tensor_axes)


def _reduction_result_to_tensor(
    result: Any,
    reference: torch.Tensor,
    layout: TensorLayout,
    numpy_axes: Any,
    *,
    keepdims: bool,
) -> Any:
    if isinstance(result, tuple):
        return tuple(
            _reduction_result_to_tensor(item, reference, layout, numpy_axes, keepdims=keepdims) for item in result
        )
    array = np.asarray(result)
    if array.ndim == 0:
        return numpy_to_tensor_storage(array)
    if keepdims or array.ndim == reference.ndim:
        return numpy_to_tensor_layout(array, layout)
    tensor_result = numpy_to_tensor_storage(array)
    if numpy_axes is None or isinstance(numpy_axes, str):
        return tensor_result
    axes = (numpy_axes,) if isinstance(numpy_axes, int) else tuple(numpy_axes)
    reduced_numpy_axes = {int(axis) % reference.ndim for axis in axes}
    tensor_axis_to_numpy = _CHANNEL_LAST_TO_TENSOR[layout]
    numpy_axis_to_tensor = _TENSOR_TO_CHANNEL_LAST[layout]
    reduced_tensor_axes = {numpy_axis_to_tensor[axis] for axis in reduced_numpy_axes}
    remaining_numpy_axes = [axis for axis in range(reference.ndim) if axis not in reduced_numpy_axes]
    desired_numpy_axes = [
        numpy_axis
        for tensor_axis, numpy_axis in enumerate(tensor_axis_to_numpy)
        if tensor_axis not in reduced_tensor_axes
    ]
    permutation = tuple(remaining_numpy_axes.index(axis) for axis in desired_numpy_axes)
    return tensor_result.permute(permutation) if permutation != tuple(range(len(permutation))) else tensor_result


@overload
def dispatch_tensor_reduction(
    image: torch.Tensor,
    layout: TensorLayout | None,
    numpy_router: Callable[..., tuple[object, object]],
    axis: Any,
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def dispatch_tensor_reduction(
    image: torch.Tensor,
    layout: TensorLayout | None,
    numpy_router: Callable[..., float | np.generic | np.ndarray | torch.Tensor],
    axis: Any,
    kwargs: dict[str, Any],
) -> torch.Tensor: ...


def dispatch_tensor_reduction(
    image: torch.Tensor,
    layout: TensorLayout | None,
    numpy_router: Callable[..., Any],
    axis: Any,
    kwargs: dict[str, Any],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reduce a channel-last NumPy view and restore scalar/vector/matrix Tensor outputs."""
    if layout is None:
        msg = "Tensor image calls require an explicit layout."
        raise TypeError(msg)
    numpy_axes = _tensor_reduction_axes_to_numpy(axis, layout)
    result = numpy_router(
        tensor_to_numpy_channel_last(image, layout),
        axis=numpy_axes,
        **kwargs,
    )
    return cast(
        "torch.Tensor | tuple[torch.Tensor, torch.Tensor]",
        _reduction_result_to_tensor(result, image, layout, numpy_axes, keepdims=kwargs["keepdims"]),
    )
