"""Uint8 shared and per-channel lookup tables with explicit output storage."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, cast, overload

import cv2
import numpy as np
import stringzilla as sz
import torch

from albucore.tensor_bridge import numpy_to_tensor_layout, numpy_to_tensor_storage, tensor_to_numpy_channel_last
from albucore.utils import (
    _LINUX_X86_64,
    _MACOS_ARM64,
    _MAX_OPENCV_CHANNELS,
    MAX_OPENCV_WORKING_CHANNELS,
    _opencv_elementwise_view,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from albucore._types import TensorLayout


__all__ = ["apply_uint8_lut"]

_TENSOR_SHARED_LUT_DIRECT_SUPPORTED = _MACOS_ARM64 or _LINUX_X86_64
_TENSOR_SHARED_LUT_MIN_ELEMENTS = 61_440 if _MACOS_ARM64 else 230_400 if _LINUX_X86_64 else sys.maxsize


def _cv2_lut_channel_last(img: NDArray[np.uint8], lut: np.ndarray, *, out: np.ndarray | None = None) -> np.ndarray:
    if out is not None and not out.flags.c_contiguous:
        np.copyto(out, _cv2_lut_channel_last(img, lut))
        return out
    num_channels = img.shape[-1]
    result = np.empty(img.shape, dtype=lut.dtype) if out is None else out
    if num_channels > _MAX_OPENCV_CHANNELS:
        if not img.size:
            return result
        for channel in range(num_channels):
            plane = img[..., channel]
            table = lut if lut.ndim == 1 else np.ascontiguousarray(lut[:, 0, channel])
            result[..., channel] = cv2.LUT(plane.reshape(-1, img.shape[-2]), table).reshape(plane.shape)
        return result
    source = img if img.ndim == 3 else np.ascontiguousarray(img).reshape(-1, img.shape[-2], num_channels)
    # Flattening first removes zero strides on singleton axes without copying.
    cv2.LUT(source, lut, dst=result.reshape(-1).reshape(source.shape))
    return result


def _apply_float_lut(
    img: NDArray[np.uint8],
    lut: np.ndarray,
    *,
    out: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Apply uint8→float32 LUTs, retaining planar storage where the channel loop wins."""
    lut = lut.astype(np.float32, copy=False)
    if lut.ndim == 1:
        if out is not None and out.flags.c_contiguous:
            source = _opencv_elementwise_view(img)
            cv2.LUT(source, lut, dst=out.reshape(-1).reshape(source.shape))
            return out
        shared_result = cast("NDArray[np.float32]", cv2.LUT(_opencv_elementwise_view(img), lut).reshape(img.shape))
        if out is not None:
            np.copyto(out, shared_result)
            return out
        return shared_result

    num_channels = img.shape[-1]
    if img.flags["C_CONTIGUOUS"] or num_channels > MAX_OPENCV_WORKING_CHANNELS:
        return cast("NDArray[np.float32]", _cv2_lut_channel_last(img, lut, out=out))

    # CHW-derived views avoid interleaving the full input and float32 output.
    result = np.empty_like(img, dtype=np.float32) if out is None else out
    for i in range(num_channels):
        plane_lut = np.ascontiguousarray(lut[:, 0, i])
        plane_out = result[..., i]
        # OpenCV reads a batch plane (N, H, W) as an image with W channels, so pass it as rows.
        plane = img[..., i].reshape(-1, img.shape[-2])
        if plane_out.flags.c_contiguous:
            cv2.LUT(plane, plane_lut, dst=plane_out.reshape(plane.shape))
        else:
            plane_out[...] = cv2.LUT(plane, plane_lut).reshape(plane_out.shape)
    return result


def _strided_uint8_lut_out(img: NDArray[np.uint8], lut: NDArray[np.uint8], out: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if img.flags.c_contiguous:
        np.copyto(out, apply_uint8_lut(img, lut))
    else:
        working = np.ascontiguousarray(img)
        apply_uint8_lut(working, lut, out=working)
        np.copyto(out, working)
    return out


def _apply_per_channel_uint8_luts(
    img: NDArray[np.uint8],
    luts: NDArray[np.uint8],
    *,
    out: NDArray[np.uint8] | None,
) -> NDArray[np.uint8]:
    """Apply ``(256, 1, C)`` tables without allocating a second result for contiguous outputs."""
    num_channels = img.shape[-1]
    if num_channels == 1:
        return apply_uint8_lut(img, luts[:, 0, 0], out=out)

    if img.flags.c_contiguous or num_channels > MAX_OPENCV_WORKING_CHANNELS:
        return cast("NDArray[np.uint8]", _cv2_lut_channel_last(img, luts, out=out))

    if (
        img.ndim == 3
        and img.strides[1:] == (num_channels, 1)
        and img.strides[0] >= img.shape[1] * num_channels
        and (out is None or out.flags.c_contiguous)
    ):
        return cast("NDArray[np.uint8]", _cv2_lut_channel_last(img, luts, out=out))

    result = np.empty_like(img) if out is None else out
    for i in range(num_channels):
        apply_uint8_lut(img[..., i], np.ascontiguousarray(luts[:, 0, i]), out=result[..., i])
    return result


def _apply_batch_uint8_luts(
    img: NDArray[np.uint8],
    luts: NDArray[np.uint8],
    *,
    out: NDArray[np.uint8] | None,
) -> NDArray[np.uint8]:
    """Apply per-image ``(N, 256)`` or ``(N, 256, 1, C)`` tables into one batch output."""
    result = np.empty(img.shape, dtype=np.uint8) if out is None else out
    if luts.ndim == 4:
        if img.shape[-1] == 1:
            luts = np.ascontiguousarray(luts[:, :, 0, 0])
        else:
            for index in range(img.shape[0]):
                _apply_per_channel_uint8_luts(img[index], luts[index], out=result[index])
            return result

    if img.flags.c_contiguous and result.flags.c_contiguous and luts.flags.c_contiguous:
        if img is result:
            for index in range(img.shape[0]):
                sz.translate(
                    memoryview(cast("Any", result[index])),
                    memoryview(cast("Any", luts[index])),
                    inplace=True,
                )
        else:
            for index in range(img.shape[0]):
                sz.translate(
                    memoryview(cast("Any", img[index])),
                    memoryview(cast("Any", luts[index])),
                    out=memoryview(cast("Any", result[index])),
                )
        return result

    for index in range(img.shape[0]):
        apply_uint8_lut(img[index], np.ascontiguousarray(luts[index]), out=result[index])
    return result


def _tensor_batch_shared_uint8_lut(
    img: torch.Tensor,
    luts: NDArray[np.uint8],
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Apply per-image ``(N, 256)`` tables to contiguous batch Tensor storage."""
    result_tensor = torch.empty_like(img) if out is None else out
    source = img.numpy()
    destination = result_tensor.numpy()
    tables = np.ascontiguousarray(luts)
    if out is img:
        for index in range(source.shape[0]):
            sz.translate(
                memoryview(cast("Any", destination[index])),
                memoryview(cast("Any", tables[index])),
                inplace=True,
            )
    else:
        for index in range(source.shape[0]):
            sz.translate(
                memoryview(cast("Any", source[index])),
                memoryview(cast("Any", tables[index])),
                out=memoryview(cast("Any", destination[index])),
            )
    return result_tensor


def _tensor_batch_planar_uint8_lut(
    img: torch.Tensor,
    lut: NDArray[np.uint8],
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Apply ``(N, 256, 1, C)`` tables to contiguous channel-first batch storage."""
    channels = lut.shape[3]
    if channels == 1:
        return _tensor_batch_shared_uint8_lut(img, np.ascontiguousarray(lut[:, :, 0, 0]), out=out)
    source = img.numpy()
    result_tensor = torch.empty_like(img) if out is None else out
    destination = result_tensor.numpy()
    inplace = out is img
    for batch_index in range(source.shape[0]):
        tables = np.ascontiguousarray(lut[batch_index, :, 0, :].T)
        src_item = source[batch_index]
        dst_item = destination[batch_index]
        for channel in range(channels):
            if inplace:
                sz.translate(
                    memoryview(cast("Any", src_item[channel])),
                    memoryview(cast("Any", tables[channel])),
                    inplace=True,
                )
            else:
                sz.translate(
                    memoryview(cast("Any", src_item[channel])),
                    memoryview(cast("Any", tables[channel])),
                    out=memoryview(cast("Any", dst_item[channel])),
                )
    return result_tensor


def _tensor_planar_uint8_lut(
    img: torch.Tensor,
    lut: NDArray[np.uint8],
    layout: TensorLayout,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Apply ``(256, 1, C)`` or ``(N, 256, 1, C)`` tables to contiguous channel-first storage."""
    if lut.ndim == 4:
        return _tensor_batch_planar_uint8_lut(img, lut, out=out)
    channels = lut.shape[2]
    if channels == 1:
        return _tensor_shared_uint8_lut(img, np.ascontiguousarray(lut[:, 0, 0]), out=out)
    tables = np.ascontiguousarray(lut[:, 0, :].T)
    source = img.numpy()
    result_tensor = torch.empty_like(img) if out is None else out
    destination = result_tensor.numpy()
    inplace = out is img
    if layout in ("CHW", "CDHW"):
        for channel in range(channels):
            if inplace:
                sz.translate(
                    memoryview(cast("Any", source[channel])),
                    memoryview(cast("Any", tables[channel])),
                    inplace=True,
                )
            else:
                sz.translate(
                    memoryview(cast("Any", source[channel])),
                    memoryview(cast("Any", tables[channel])),
                    out=memoryview(cast("Any", destination[channel])),
                )
    else:
        for batch_index in range(source.shape[0]):
            src_item = source[batch_index]
            dst_item = destination[batch_index]
            for channel in range(channels):
                if inplace:
                    sz.translate(
                        memoryview(cast("Any", src_item[channel])),
                        memoryview(cast("Any", tables[channel])),
                        inplace=True,
                    )
                else:
                    sz.translate(
                        memoryview(cast("Any", src_item[channel])),
                        memoryview(cast("Any", tables[channel])),
                        out=memoryview(cast("Any", dst_item[channel])),
                    )
    return result_tensor


def _tensor_shared_uint8_lut(img: torch.Tensor, lut: NDArray[np.uint8], *, out: torch.Tensor | None) -> torch.Tensor:
    if out is None:
        if (
            _TENSOR_SHARED_LUT_DIRECT_SUPPORTED
            and img.numel() >= _TENSOR_SHARED_LUT_MIN_ELEMENTS
            and img.is_contiguous()
        ):
            source = img.numpy()
            result = np.empty(img.shape, dtype=np.uint8)
            sz.translate(
                memoryview(cast("Any", source)),
                memoryview(cast("Any", lut)),
                out=memoryview(cast("Any", result)),
            )
            return torch.from_numpy(result)
        result = np.array(img.numpy(), copy=True, order="C")
        sz.translate(memoryview(cast("Any", result)), memoryview(cast("Any", lut)), inplace=True)
        return torch.from_numpy(result)
    if out is img:
        view = img.numpy()
        if view.flags.c_contiguous:
            sz.translate(memoryview(cast("Any", view)), memoryview(cast("Any", lut)), inplace=True)
        else:
            apply_uint8_lut(view, lut, out=view)
        return img
    if out.is_contiguous():
        if (
            _TENSOR_SHARED_LUT_DIRECT_SUPPORTED
            and img.numel() >= _TENSOR_SHARED_LUT_MIN_ELEMENTS
            and img.is_contiguous()
        ):
            source = img.numpy()
            destination = out.numpy()
            sz.translate(
                memoryview(cast("Any", source)),
                memoryview(cast("Any", lut)),
                out=memoryview(cast("Any", destination)),
            )
            return out
        out.copy_(img)
        view = out.numpy()
        sz.translate(memoryview(cast("Any", view)), memoryview(cast("Any", lut)), inplace=True)
    else:
        source = img.numpy()
        working = np.ascontiguousarray(source)
        if working is source:
            result = np.empty(source.shape, dtype=np.uint8)
            sz.translate(
                memoryview(cast("Any", source)),
                memoryview(cast("Any", lut)),
                out=memoryview(cast("Any", result)),
            )
        else:
            result = working
            sz.translate(memoryview(cast("Any", result)), memoryview(cast("Any", lut)), inplace=True)
        out.copy_(numpy_to_tensor_storage(result))
    return out


def _apply_tensor_uint8_lut(
    img: torch.Tensor,
    lut: NDArray[np.uint8],
    *,
    out: torch.Tensor | None,
    layout: TensorLayout | None,
) -> torch.Tensor:
    if lut.ndim == 1:
        return _tensor_shared_uint8_lut(img, lut, out=out)
    if lut.ndim == 2:
        if img.is_contiguous() and (out is None or out.is_contiguous()):
            return _tensor_batch_shared_uint8_lut(img, lut, out=out)
        result_tensor = torch.empty_like(img) if out is None else out
        for index in range(img.shape[0]):
            _tensor_shared_uint8_lut(img[index], np.ascontiguousarray(lut[index]), out=result_tensor[index])
        return result_tensor
    if layout is not None and img.is_contiguous() and (out is None or out.is_contiguous()):
        return _tensor_planar_uint8_lut(img, lut, layout, out=out)
    image_view = tensor_to_numpy_channel_last(img, layout)
    output_view = None if out is None else image_view if out is img else tensor_to_numpy_channel_last(out, layout)
    if lut.ndim == 4:
        result = _apply_batch_uint8_luts(image_view, lut, out=output_view)
    else:
        result = _apply_per_channel_uint8_luts(image_view, lut, out=output_view)
    return numpy_to_tensor_layout(result, cast("TensorLayout", layout)) if out is None else out


@overload
def apply_uint8_lut(
    img: NDArray[np.uint8],
    lut: NDArray[np.uint8],
    *,
    out: NDArray[np.uint8] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.uint8]: ...


@overload
def apply_uint8_lut(
    img: torch.Tensor,
    lut: NDArray[np.uint8],
    *,
    out: torch.Tensor | None = None,
    layout: TensorLayout | None = None,
) -> torch.Tensor: ...


def apply_uint8_lut(
    img: NDArray[np.uint8] | torch.Tensor,
    lut: NDArray[np.uint8],
    *,
    out: NDArray[np.uint8] | torch.Tensor | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.uint8] | torch.Tensor:
    """Map uint8 values through ``(256,)``, ``(N, 256)``, ``(256, 1, C)``, or ``(N, 256, 1, C)`` tables.

    Without ``out``, allocate a writable result without writing input storage. A supplied output has the same shape,
    uint8 dtype, container and logical layout as the input and is returned by identity. Tensor output mutations
    update PyTorch's version counter, including writes performed through NumPy-backed storage.
    Writable strided outputs and ``out=img`` are supported; other overlapping views and
    overlap with the table are outside the contract. Strides may require a temporary.

    NumPy uses channel-last images, batches and volumes. Per-channel Tensor calls require
    an explicit ``layout``; shared tables operate on bytes independently of layout.
    The caller validates images, outputs, layout, table shape and table contiguity.
    """
    if isinstance(img, torch.Tensor):
        return _apply_tensor_uint8_lut(img, lut, out=cast("torch.Tensor | None", out), layout=layout)
    if lut.ndim in (2, 4):
        return _apply_batch_uint8_luts(img, lut, out=cast("NDArray[np.uint8] | None", out))
    if lut.ndim != 1:
        return _apply_per_channel_uint8_luts(img, lut, out=cast("NDArray[np.uint8] | None", out))
    if out is not None:
        numpy_out = cast("NDArray[np.uint8]", out)
        if not numpy_out.flags.c_contiguous:
            return _strided_uint8_lut_out(img, lut, numpy_out)
        if img is not numpy_out and img.flags.c_contiguous:
            sz.translate(
                memoryview(cast("Any", img)),
                memoryview(cast("Any", lut)),
                out=memoryview(cast("Any", numpy_out)),
            )
        else:
            if numpy_out is not img:
                np.copyto(numpy_out, img)
            sz.translate(memoryview(cast("Any", numpy_out)), memoryview(cast("Any", lut)), inplace=True)
        return numpy_out
    source = np.ascontiguousarray(img)
    result = np.empty(img.shape, dtype=np.uint8)
    sz.translate(
        memoryview(cast("Any", source)),
        memoryview(cast("Any", lut)),
        out=memoryview(cast("Any", result)),
    )
    return result
