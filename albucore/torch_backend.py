"""CPU Torch kernels for large NumPy arrays.

Torch is an Albucore dependency. The helpers activate only for large, writable
arrays with compatible strides, so the NumPy wrapper and Torch Tensor can share
CPU storage without an input repair copy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypeGuard, cast

import numpy as np
import torch

if TYPE_CHECKING:
    from numpy.typing import NDArray


TORCH_MIN_ELEMENTS = 512 * 1024
TORCH_FLOAT16_TO_UINT8_MIN_ELEMENTS = 12_288

# upstream: pytorch/pytorch#188792, fixed in Torch 2.16. Torch sends float sqrt, exp and other unary ops to MKL VML,
# which picks a kernel on its first call without synchronization: a first call from several threads can compute one
# thread's chunk with about half the bits. One serial call settles the choice for every VML function.
torch.sqrt(torch.ones(1, dtype=torch.float32, device="cpu"))


def _is_torch_compatible_array(array: np.ndarray, *, minimum_elements: int | None = None) -> bool:
    """Check whether a NumPy array can use a measured Torch CPU route without an input repair copy."""
    if minimum_elements is None:
        minimum_elements = TORCH_MIN_ELEMENTS
    return array.size >= minimum_elements and array.flags.writeable and all(stride >= 0 for stride in array.strides)


def _is_half_torch_compatible(array: np.ndarray, minimum_elements: int) -> TypeGuard[NDArray[np.float16]]:
    """Return whether a writable, nonnegative-stride half array meets the CPU Torch size threshold."""
    return (
        array.dtype == np.float16
        and array.size >= minimum_elements
        and array.flags.writeable
        and all(stride >= 0 for stride in array.strides)
    )


def _single_channel_half_parameter(value: np.ndarray) -> float | None:
    if value.dtype == np.float16:
        return float(value[0])
    try:
        scalar = float(value[0])
    except (OverflowError, TypeError, ValueError):
        return None
    if not -65_504 <= scalar <= 65_504:
        return None
    half_scalar = np.float16(scalar)
    return float(half_scalar) if float(half_scalar) == scalar else None


def _half_parameter(
    value: float | np.ndarray,
    array: np.ndarray,
) -> torch.Tensor | float | None:
    if not isinstance(value, np.ndarray):
        return float(value)
    if value.dtype != np.float16 and value.ndim == array.ndim:
        return None
    if not value.flags.writeable or any(stride < 0 for stride in value.strides):
        return None
    if value.ndim == 1 and value.size == array.shape[-1] == 1:
        return _single_channel_half_parameter(value)
    if value.dtype != np.float16:
        parameter = value.astype(np.float16)
        if not np.array_equal(value, parameter.astype(value.dtype)):
            return None
    else:
        parameter = value
    if not parameter.flags.c_contiguous:
        parameter = np.ascontiguousarray(parameter)
    if parameter.ndim == 1 and parameter.size == array.shape[-1]:
        parameter = parameter.reshape((1,) * (array.ndim - 1) + (array.shape[-1],))
    return torch.from_numpy(parameter)


def float16_pointwise_torch(
    array: np.ndarray,
    operation: Literal["add", "multiply", "power"],
    value: float | np.ndarray,
    *,
    minimum_elements: int,
    out: NDArray[np.float16] | None = None,
) -> NDArray[np.float16] | None:
    """Apply a measured eager CPU half operation without widening the image buffer."""
    if not _is_half_torch_compatible(array, minimum_elements):
        return None
    if out is not None and any(stride < 0 for stride in out.strides):
        return None
    parameter = _half_parameter(value, array)
    if parameter is None:
        return None
    image = torch.from_numpy(array)
    destination = None if out is None else torch.from_numpy(out)
    if operation == "add":
        result = torch.add(image, parameter, out=destination)
    elif operation == "multiply":
        result = torch.mul(image, parameter, out=destination)
    else:
        result = torch.pow(image, parameter, out=destination)
    if out is not None:
        return out
    return cast("NDArray[np.float16]", result.numpy())


def _float16_unary_torch(
    array: np.ndarray,
    operation: Literal["exp", "sqrt"],
    *,
    minimum_elements: int,
    out: NDArray[np.float16] | None = None,
) -> NDArray[np.float16] | None:
    """Apply a measured CPU half unary operation without a float32 image buffer."""
    if not _is_half_torch_compatible(array, minimum_elements):
        return None
    if out is not None and any(stride < 0 for stride in out.strides):
        return None
    image = torch.from_numpy(array)
    destination = None if out is None else torch.from_numpy(out)
    result = torch.exp(image, out=destination) if operation == "exp" else torch.sqrt(image, out=destination)
    if out is not None:
        return out
    return cast("NDArray[np.float16]", result.numpy())


def sqrt_uint8_torch(
    array: NDArray[np.uint8],
    *,
    minimum_elements: int,
    out: NDArray[np.float32] | None = None,
) -> NDArray[np.float32] | None:
    """Apply a measured CPU float32 square root to uint8 input without a NumPy float32 image copy."""
    if not _is_torch_compatible_array(array, minimum_elements=minimum_elements):
        return None
    if out is not None and any(stride < 0 for stride in out.strides):
        return None
    source = torch.from_numpy(array)
    if out is None:
        result = source.to(torch.float32)
        result.sqrt_()
        return cast("NDArray[np.float32]", result.numpy())
    destination = torch.from_numpy(out)
    destination.copy_(source)
    destination.sqrt_()
    return out


def uint8_to_float_torch(
    image: NDArray[np.uint8],
    dtype: np.dtype[np.float16] | np.dtype[np.float32],
    divisor: float,
    *,
    minimum_elements: int,
    out: NDArray[np.float16] | NDArray[np.float32] | None = None,
) -> NDArray[np.float16] | NDArray[np.float32] | None:
    """Convert contiguous uint8 input to floating point and divide in place with a Torch CPU kernel."""
    if not image.flags.c_contiguous or not _is_torch_compatible_array(image, minimum_elements=minimum_elements):
        return None
    if out is not None and any(stride < 0 for stride in out.strides):
        return None
    source = torch.from_numpy(image)
    target_dtype = torch.float32 if dtype == np.float32 else torch.float16
    if out is None:
        result = source.to(target_dtype)
        if divisor != 1:
            result.div_(divisor)
        return cast("NDArray[np.float16] | NDArray[np.float32]", result.numpy())
    destination = torch.from_numpy(out)
    if divisor != 1 and dtype == np.float16 and not out.flags.c_contiguous:
        # Strided half division can narrow the divisor to float16; divide in float32, then cast.
        working = source.to(torch.float32)
        working.div_(divisor)
        destination.copy_(working)
        return out
    destination.copy_(source)
    if divisor != 1:
        destination.div_(divisor)
    return out


def multiply_add_float16_torch(
    array: np.ndarray,
    factor: float | np.ndarray,
    bias: float | np.ndarray,
    *,
    minimum_elements: int,
    out: NDArray[np.float16] | None = None,
) -> NDArray[np.float16] | None:
    """Compute the measured two-rounding half route on shared CPU input."""
    if not _is_half_torch_compatible(array, minimum_elements):
        return None
    factor_tensor = _half_parameter(factor, array)
    bias_tensor = _half_parameter(bias, array)
    if factor_tensor is None or bias_tensor is None:
        return None
    image = torch.from_numpy(array)
    product = image * factor_tensor
    if out is not None and all(stride >= 0 for stride in out.strides):
        torch.add(product, bias_tensor, out=torch.from_numpy(out))
        return out
    if (
        not isinstance(bias_tensor, torch.Tensor)
        or torch.broadcast_shapes(product.shape, bias_tensor.shape) == product.shape
    ):
        result_tensor = product.add_(bias_tensor)
    else:
        result_tensor = product + bias_tensor
        del product
    result = result_tensor.numpy()
    if out is not None:
        np.copyto(out, result)
        return out
    return cast("NDArray[np.float16]", result)


def _parameter_tensor(value: float | np.ndarray, ndim: int, channels: int) -> torch.Tensor:
    """Create a float32 scalar or broadcastable channel-last Torch parameter."""
    if not isinstance(value, np.ndarray):
        return torch.tensor(value, dtype=torch.float32)

    value_float32 = value.astype(np.float32, copy=False)
    if not value_float32.flags.writeable:
        value_float32 = value_float32.copy()
    tensor = torch.from_numpy(value_float32)
    return tensor.reshape((1,) * (ndim - 1) + (channels,)) if value_float32.shape == (channels,) else tensor


def quantize_uint8_torch(
    img: NDArray[np.float16] | NDArray[np.float32],
    max_value: float,
    *,
    minimum_elements: int | None = None,
    out: NDArray[np.uint8] | None = None,
) -> NDArray[np.uint8] | None:
    """Scale, round, and saturate floating input to uint8 with a Torch CPU kernel."""
    if minimum_elements is None and img.dtype == np.float16:
        minimum_elements = TORCH_FLOAT16_TO_UINT8_MIN_ELEMENTS
    if img.dtype not in (np.float16, np.float32) or not _is_torch_compatible_array(
        img,
        minimum_elements=minimum_elements,
    ):
        return None
    tensor = torch.from_numpy(img)
    if img.dtype == np.float16:
        result = tensor.to(torch.float32)
        result.mul_(max_value).round_().clamp_(0.0, 255.0)
    else:
        result = (tensor * max_value).round_().clamp_(0.0, 255.0)
    if out is not None and all(stride >= 0 for stride in out.strides):
        torch.from_numpy(out).copy_(result)
        return out
    result = result.to(torch.uint8)
    if out is not None:
        np.copyto(out, result.numpy())
        return out
    return cast("NDArray[np.uint8]", result.numpy())


def _row_parameter_tensor(
    value: float | np.ndarray,
    image_shape: tuple[int, ...],
    width: int,
    channels: int,
) -> torch.Tensor | None:
    """Create a float32 row-tiled (width * channels) or full-field 2D Torch parameter."""
    if not isinstance(value, np.ndarray):
        return torch.full((width * channels,), float(value), dtype=torch.float32)
    value_float32 = value.astype(np.float32, copy=False)
    if not value_float32.flags.writeable or any(stride < 0 for stride in value_float32.strides):
        value_float32 = value_float32.copy()
    if value_float32.ndim == 0:
        return torch.full((width * channels,), float(value_float32), dtype=torch.float32)
    if value_float32.shape == (channels,):
        if not value_float32.flags.c_contiguous:
            value_float32 = np.ascontiguousarray(value_float32)
        return torch.from_numpy(value_float32).repeat(width)
    if value_float32.shape == image_shape:
        if not value_float32.flags.c_contiguous:
            value_float32 = np.ascontiguousarray(value_float32)
        return torch.from_numpy(value_float32).reshape(-1, width * channels)
    return None


def normalize_float16_torch(
    img: NDArray[np.float16],
    mean: float | np.ndarray,
    denominator: float | np.ndarray,
    *,
    minimum_elements: int,
    out: NDArray[np.float16] | None = None,
) -> NDArray[np.float16] | None:
    """Write the rounded fused result into half storage without a Tensor-owned return view."""
    if img.shape[-1] <= 1 or not img.flags.c_contiguous or not _is_half_torch_compatible(img, minimum_elements):
        return None
    channels = img.shape[-1]
    width = img.shape[-2]
    mean_row = _row_parameter_tensor(mean, img.shape, width, channels)
    denominator_row = _row_parameter_tensor(denominator, img.shape, width, channels)
    if mean_row is not None and denominator_row is not None:
        rows = torch.from_numpy(img).reshape(-1, width * channels)
        result = np.empty_like(img) if out is None else out
        direct = result.flags.c_contiguous and all(stride >= 0 for stride in result.strides)
        diff = torch.sub(rows, mean_row)
        diff.mul_(denominator_row)
        if direct:
            torch.from_numpy(result).reshape(rows.shape).copy_(diff)
        else:
            np.copyto(result, diff.to(torch.float16).numpy().reshape(img.shape))
        return result
    # Type promotion narrows 0-D float32 controls to float16 next to a half image, losing or overflowing the bias.
    if not isinstance(mean, np.ndarray):
        mean = np.array([mean], dtype=np.float32)
    if not isinstance(denominator, np.ndarray):
        denominator = np.array([denominator], dtype=np.float32)
    mean_tensor = _parameter_tensor(mean, img.ndim, channels)
    denominator_tensor = _parameter_tensor(denominator, img.ndim, channels)
    image = torch.from_numpy(img)
    result = np.empty_like(img) if out is None else out
    direct = all(stride >= 0 for stride in result.strides)
    destination = torch.from_numpy(result) if direct else torch.empty_like(image)
    torch.addcmul(-mean_tensor * denominator_tensor, image, denominator_tensor, out=destination)
    if not direct:
        np.copyto(result, destination.numpy())
    return result


def reduce_sum_torch(
    arr: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    axes: tuple[int, ...],
    *,
    keepdims: bool,
    minimum_elements: int | None = None,
) -> np.generic | np.ndarray | None:
    """Match Albucore's float64 sum accumulator for a preselected float16/float32 CPU Torch path."""
    if not _is_torch_compatible_array(arr, minimum_elements=minimum_elements):
        return None
    if arr.dtype not in (np.float16, np.float32):
        return None
    image = torch.from_numpy(arr)
    if len(axes) == arr.ndim and not keepdims:
        return np.float64(torch.sum(image, dtype=torch.float64).numpy())
    return np.asarray(torch.sum(image, dim=axes, dtype=torch.float64, keepdim=keepdims).numpy())
