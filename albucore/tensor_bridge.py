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

# upstream: pytorch/pytorch#209550 (open): when closed, re-measure the _MIN_*_SPLIT_PIXELS thresholds.
_MIN_SPLIT_PIXELS = 8192
_MIN_ORIENTED_SPLIT_PIXELS = 32768
_MIN_UINT8_DENSE_SPLIT_PIXELS = 6144
_MIN_UINT8_DENSE_ORIENTED_SPLIT_PIXELS = 20_480 if _LINUX_X86_64 else 12_288
_MIN_FLIP_PIXELS = 4096
# Beyond this channel count, copying to channel-last before the channel-first copy costs more than it saves.
_MAX_BLOCK_COPY_FIRST_CHANNELS = 4
_FLOAT32_BYTES = 4
# Linux x86_64 pixel counts from which a dense copy and split beats NumPy's channel-first copy of a strided view.
_MIN_LINUX_UINT8_COPY_FIRST_PIXELS = 16_384
_MIN_LINUX_HALF_COPY_FIRST_PIXELS = 32_768
_MIN_LINUX_TRANSPOSED_FLOAT_COPY_FIRST_PIXELS = 262_144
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
    if 2 <= channels <= 5 and _can_split_channels(array):
        return torch.from_numpy(
            _split_channel_last(array, channel_first.shape, batched=layout in ("NCHW", "NCDHW")),
        )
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
    """Copy a view to channel-last C order where that beats writing its channel planes from the view."""
    channels = array.shape[-1]
    if array.flags.c_contiguous or channels > _MAX_BLOCK_COPY_FIRST_CHANNELS:
        return None
    # One channel needs no second pass, and `_contiguous_storage` flips a dense mirrored plane with less overhead.
    if channels == 1:
        mirrored_dense = (
            array.strides[-2] == -array.itemsize
            and array.dtype in _OPENCV_FLIP_DTYPES
            and array[..., ::-1, :].flags.c_contiguous
        )
        return None if mirrored_dense else block_copy(array)
    if array.dtype not in _OPENCV_COPY_DTYPES:
        return None
    pixels = array.size // channels
    if not _LINUX_X86_64:
        large = pixels >= _MIN_SPLIT_PIXELS * (2 if array.itemsize == _FLOAT32_BYTES else 1)
        return block_copy(array) if large else None
    if array.itemsize == 1:
        minimum = _MIN_LINUX_UINT8_COPY_FIRST_PIXELS
    elif array.itemsize < _FLOAT32_BYTES:
        minimum = _MIN_LINUX_HALF_COPY_FIRST_PIXELS
    elif abs(array.strides[-3]) < abs(array.strides[-2]):
        minimum = _MIN_LINUX_TRANSPOSED_FLOAT_COPY_FIRST_PIXELS
    else:
        return None
    # Linux x86_64 splits only dense arrays, so crops are worth copying there as well.
    return c_order_copy(array) if pixels >= minimum else None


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


# upstream: none; the uint16 views feed cv2.split, cv2.mixChannels and cv2.flip, which have no CV_16F Issue yet; #30216,
# #30366 and #30360 do not remove them.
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


def _split_channel_last(array: np.ndarray, shape: tuple[int, ...], *, batched: bool) -> np.ndarray:
    channels = array.shape[-1]
    output = np.empty(shape, dtype=array.dtype)
    source = _opencv_storage(array)
    planes = _opencv_storage(output)
    mapping = [index for channel in range(channels) for index in (channel, channel)] if channels == 5 else None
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


def _can_split_channels(array: np.ndarray) -> bool:
    channels = array.shape[-1]
    minimum = _MIN_ORIENTED_SPLIT_PIXELS if channels == 5 else _MIN_SPLIT_PIXELS
    dense_minimum = minimum
    if array.dtype == np.uint8:
        dense_minimum = _MIN_UINT8_DENSE_ORIENTED_SPLIT_PIXELS if channels == 5 else _MIN_UINT8_DENSE_SPLIT_PIXELS
    if (
        not (_MACOS_ARM64 or _LINUX_X86_64)
        or not dense_minimum * channels <= array.size <= _OPENCV_INT_MAX
        or array.dtype not in _OPENCV_COPY_DTYPES
        or not array.flags.aligned
    ):
        return False
    if array.flags.c_contiguous:
        return True
    # upstream: https://github.com/opencv/opencv/issues/31694, fixed by https://github.com/opencv/opencv/pull/31696
    # On Linux x86_64 `cv2.split` of padded rows is up to 12 times slower when an output plane starts 16 bytes off a
    # 32-byte boundary, as half of NumPy's allocations do. Splitting a dense copy does not depend on the address.
    if _LINUX_X86_64:
        return False

    area = int(array.shape[-3]) * int(array.shape[-2])
    return area >= minimum and _can_split_strided(array, channels, area) and _interleaved_rows(array)


def _can_split_strided(array: np.ndarray, channels: int, area: int) -> bool:
    reverse_rows = array.strides[-3] < 0
    reverse_cols = array.strides[-2] < 0
    if not reverse_rows:
        return True
    if area < _MIN_ORIENTED_SPLIT_PIXELS or (channels == 2 and array.itemsize == 4):
        return False
    return not reverse_cols or (array.itemsize < 4 and (channels < 5 or array.itemsize == 1))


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
            and source.shape[-2] * source.shape[-1] >= _MIN_ORIENTED_SPLIT_PIXELS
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
