"""Pointwise arithmetic: add, multiply, power and multiply-add."""

import math
import sys
from typing import Any, Literal, TypeAlias, cast, overload

import cv2
import numkong as nk
import numpy as np
import torch
from numpy.typing import NDArray

from albucore._float_cast import _cast_float_numpy
from albucore._types import ImageArrayT, ValueType
from albucore.lut import _tensor_shared_uint8_lut
from albucore.lut import apply_uint8_lut as _apply_uint8_lut
from albucore.tensor_bridge import (
    TensorLayout,
    numpy_to_tensor_layout,
    numpy_to_tensor_storage,
    tensor_operand_to_numpy,
    tensor_to_numpy_channel_last,
)
from albucore.torch_backend import (
    float16_pointwise_torch,
    multiply_add_float16_torch,
)
from albucore.utils import (
    _FLOAT32_MAX,
    _LINUX_X86_64,
    _MACOS_ARM64,
    _TENSOR_CHANNEL_AXES,
    MAX_OPENCV_WORKING_CHANNELS,
    NUM_RGB_CHANNELS,
    _batch_operand,
    _broadcast_channel_vector,
    _is_float16_image,
    _is_float32_image,
    _is_uint8_image,
    _opencv_elementwise_view,
    _torch_can_wrap,
    clip,
    convert_value,
    get_num_channels,
)
from albucore.weighted import (
    _NUMKONG_NEON,
    _NUMKONG_NEON_HALF,
    _blend_numkong,
)

_NUMPY_OPERATIONS = {"multiply": np.multiply, "add": np.add, "power": np.power}
_UINT8_DOMAIN_FLOAT32: NDArray[np.float32] = np.arange(256, dtype=np.float32)
_UINT8_DOMAIN_FLOAT32.setflags(write=False)
_UINT8_DOMAIN_FLOAT32_COL: NDArray[np.float32] = _UINT8_DOMAIN_FLOAT32.reshape(256, 1, 1)

_PreparedValue: TypeAlias = float | int | np.floating[Any] | np.ndarray
_FLOAT32_COMPATIBLE_OPERAND_DTYPES: frozenset[np.dtype[Any]] = frozenset(
    np.dtype(dtype) for dtype in (np.bool_, np.uint8, np.int8, np.uint16, np.int16, np.float16, np.float32)
)
_TORCH_FLOAT16_MIN_ELEMENTS = 16_384
_TORCH_FLOAT16_ROW_VECTOR_MIN_ELEMENTS = 65_536 if _MACOS_ARM64 else _TORCH_FLOAT16_MIN_ELEMENTS
_TORCH_FLOAT16_COMPOUND_MIN_ELEMENTS = 4_096 if _MACOS_ARM64 else 1_024 if _LINUX_X86_64 else 230_400
_NUMKONG_FLOAT16_MIN_ELEMENTS = 20_480
# AVX-512 FP16 NumKong ("sapphire") is the only x86 profile that was measured.
_NUMKONG_FLOAT16_X86 = _LINUX_X86_64 and bool(nk.get_capabilities().get("sapphire", False))
_LINUX_NUMKONG_FLOAT16_SCALAR_MIN_ELEMENTS = 3_072
_LINUX_NUMKONG_FLOAT16_ADD_MAX_ELEMENTS = 2_359_296
_LINUX_NUMKONG_FLOAT16_MULTIPLY_MAX_ELEMENTS = 691_200
if _NUMKONG_NEON:
    _NUMKONG_FLOAT16_SCALAR_MIN_ELEMENTS = _NUMKONG_FLOAT16_MIN_ELEMENTS
    _NUMKONG_FLOAT16_ADD_MAX_ELEMENTS = _NUMKONG_FLOAT16_MULTIPLY_MAX_ELEMENTS = sys.maxsize
elif _NUMKONG_FLOAT16_X86:
    _NUMKONG_FLOAT16_SCALAR_MIN_ELEMENTS = _LINUX_NUMKONG_FLOAT16_SCALAR_MIN_ELEMENTS
    _NUMKONG_FLOAT16_ADD_MAX_ELEMENTS = _LINUX_NUMKONG_FLOAT16_ADD_MAX_ELEMENTS
    _NUMKONG_FLOAT16_MULTIPLY_MAX_ELEMENTS = _LINUX_NUMKONG_FLOAT16_MULTIPLY_MAX_ELEMENTS
else:
    _NUMKONG_FLOAT16_SCALAR_MIN_ELEMENTS = sys.maxsize
    _NUMKONG_FLOAT16_ADD_MAX_ELEMENTS = _NUMKONG_FLOAT16_MULTIPLY_MAX_ELEMENTS = 0
_NUMPY_FLOAT16_C9_VECTOR_MIN_ELEMENTS = 184_320
_CV16F_VECTOR_MIN_ELEMENTS = 61_440
_MIXED_UINT8_ADD_MIN_ELEMENTS = 4_096 if _MACOS_ARM64 else 1_048_576
_SHARED_ADD_BAND_PIXELS = 65_536
_MACOS_UINT8_INTEGER_MULTIPLY_MAX_ELEMENTS = 61_440
_LINUX_UINT8_INTEGER_MULTIPLY_MAX_ELEMENTS = 24_576
_UINT8_INTEGER_MULTIPLY_MAX_ELEMENTS = (
    _MACOS_UINT8_INTEGER_MULTIPLY_MAX_ELEMENTS
    if _MACOS_ARM64
    else _LINUX_UINT8_INTEGER_MULTIPLY_MAX_ELEMENTS
    if _LINUX_X86_64
    else 0
)
# OpenCV rounds products through int32; 255 * 2**20 stays far inside it, so larger scalars use the saturating LUT.
_UINT8_INTEGER_MULTIPLY_MAX_SCALAR = 1 << 20
_FLOAT16_MIN_NORMAL = float(np.finfo(np.float16).tiny)
_TENSOR_DIRECT_FLOAT32_MAX_ELEMENTS = 691_200 if _MACOS_ARM64 else 76_800 if _LINUX_X86_64 else 0
_TENSOR_DIRECT_FLOAT32_OUT_MAX_ELEMENTS = 691_200 if _MACOS_ARM64 else 307_200 if _LINUX_X86_64 else 0


def _scale_numkong(
    img: ImageArrayT,
    factor: float,
    value: float,
    *,
    out: ImageArrayT | None = None,
) -> ImageArrayT:
    """Scalar affine transform via ``nk.scale`` with same-dtype output storage."""
    if out is not None and not out.flags.c_contiguous:
        np.copyto(out, _scale_numkong(img, factor, value))
        return out
    flat = np.ascontiguousarray(img).reshape(-1)
    if out is not None:
        nk.scale(flat, alpha=float(factor), beta=float(value), out=out.reshape(-1))
        return out
    result = nk.scale(flat, alpha=float(factor), beta=float(value))
    # upstream: ashvardanian/NumKong#432 (open; draft PR #433): remove the guard and cast when a release ships #433.
    if result is None:
        raise RuntimeError("nk.scale returned None")
    return cast("ImageArrayT", np.asarray(result, dtype=img.dtype).reshape(img.shape))


def _half_exact_scalar(value: object) -> float | None:
    if not isinstance(value, (float, int)):
        return None
    try:
        scalar = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    if not math.isfinite(scalar) or abs(scalar) > 65_504:
        return None
    return scalar if float(np.float16(scalar)) == scalar else None


def _opencv_float16_three_channel_vector(
    img: NDArray[np.float16],
    value: object,
    operation: Literal["add", "multiply"],
    *,
    out: NDArray[np.float16] | None = None,
) -> NDArray[np.float16] | None:
    if (
        not img.flags.c_contiguous
        or not img.flags.writeable
        or img.ndim < 3
        or img.shape[-1] != 3
        or img.size < _CV16F_VECTOR_MIN_ELEMENTS
        or not isinstance(value, np.ndarray)
        or value.ndim != 1
        or value.size != 3
    ):
        return None
    control0 = _half_exact_scalar(float(value[0]))
    control1 = _half_exact_scalar(float(value[1]))
    control2 = _half_exact_scalar(float(value[2]))
    if control0 is None or control1 is None or control2 is None:
        return None
    scalar = (control0, control1, control2, 0.0)
    if out is not None and not out.flags.c_contiguous:
        return None
    source = img.reshape(-1, img.shape[-2], 3)
    destination = None if out is None else out.reshape(source.shape)
    if operation == "add":
        result = cv2.add(source, scalar, dtype=cv2.CV_16F, dst=destination)
    else:
        result = cv2.multiply(source, scalar, dtype=cv2.CV_16F, dst=destination)
    return cast("NDArray[np.float16]", result.reshape(img.shape)) if out is None else out


def _torch_float16_row_vector(
    img: NDArray[np.float16],
    value: object,
    operation: Literal["add", "multiply"],
    *,
    out: NDArray[np.float16] | None = None,
) -> NDArray[np.float16] | None:
    """Apply an exact half-representable channel vector across contiguous (N*H, W*C) rows via Torch."""
    channels = img.shape[-1]
    if (
        channels <= 1
        or not img.flags.c_contiguous
        or not img.flags.writeable
        or not _torch_can_wrap(img)
        or any(s < 0 for s in img.strides)
        or img.ndim < 3
        or img.size < _TORCH_FLOAT16_ROW_VECTOR_MIN_ELEMENTS
        or not isinstance(value, np.ndarray)
        or value.ndim != 1
        or value.size != channels
        or value.dtype not in (np.float16, np.float32)
        or not np.all(np.isfinite(value))
    ):
        return None
    if out is not None and (
        not out.flags.c_contiguous
        or not out.flags.writeable
        or not _torch_can_wrap(out)
        or any(s < 0 for s in out.strides)
    ):
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        controls = value.astype(np.float16, copy=False)
    if value.dtype != np.float16 and not np.array_equal(value, controls.astype(np.float32)):
        return None
    if not controls.flags.c_contiguous or not controls.flags.writeable or any(s < 0 for s in controls.strides):
        controls = np.array(controls, copy=True, order="C")
    width = img.shape[-2]
    rows = torch.from_numpy(img).reshape(-1, width * channels)
    row_controls = torch.from_numpy(controls).repeat(width)
    result = np.empty_like(img) if out is None else out
    destination = torch.from_numpy(result).reshape(rows.shape)
    if operation == "multiply":
        torch.mul(rows, row_controls, out=destination)
    else:
        torch.add(rows, row_controls, out=destination)
    return result


def _numpy_float16_c9_vector_eligible(img: NDArray[np.float16], value: object) -> bool:
    return (
        img.flags.c_contiguous
        and img.flags.writeable
        and img.ndim == 3
        and img.shape[-1] == 9
        and img.size >= _NUMPY_FLOAT16_C9_VECTOR_MIN_ELEMENTS
        and isinstance(value, np.ndarray)
        and value.dtype == np.float32
        and value.flags.c_contiguous
        and value.ndim == 1
        and value.size == 9
    )


def _opencv_float16_c9_multiply_vector(
    img: NDArray[np.float16],
    value: object,
    *,
    out: NDArray[np.float16] | None = None,
) -> NDArray[np.float16] | None:
    if not isinstance(value, np.ndarray) or not _numpy_float16_c9_vector_eligible(img, value):
        return None
    if not np.all(np.isfinite(value)):
        return None
    with np.errstate(over="ignore"):
        controls = value.astype(np.float16)
    if not np.array_equal(value, controls.astype(np.float32)):
        magnitudes = np.abs(value)
        if np.any(magnitudes > 1.0) or np.any((magnitudes != 0) & (magnitudes < _FLOAT16_MIN_NORMAL)):
            return None
    if out is not None and not out.flags.c_contiguous:
        return None
    # upstream: opencv/opencv#30969 (open; PR #30970 open): remove the broadcast when a release ships #30970.
    controls = controls.reshape(1, 1, 9)
    if not _MACOS_ARM64 or (out is not None and np.shares_memory(img, out)):
        controls = np.broadcast_to(controls, img.shape)
    result = cv2.multiply(img, controls, dtype=cv2.CV_16F, dst=out)
    return cast("NDArray[np.float16]", result) if out is None else out


def _numkong_float16_c9_add_channels(
    img: NDArray[np.float16],
    value: object,
    *,
    out: NDArray[np.float16] | None = None,
) -> NDArray[np.float16] | None:
    if (
        not _NUMKONG_NEON_HALF
        or not isinstance(value, np.ndarray)
        or not _numpy_float16_c9_vector_eligible(img, value)
        or not np.all(np.isfinite(value))
    ):
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        controls = value.astype(np.float16)
    if not np.array_equal(value, controls.astype(np.float32)):
        return None
    control_image = np.broadcast_to(controls.reshape(1, 1, 9), img.shape)
    if out is not None:
        if not out.flags.c_contiguous:
            return None
        nk.add(img, control_image, out=out)
        return out
    result = nk.add(img, control_image)
    # upstream: ashvardanian/NumKong#432 (open; draft PR #433): remove the guard and cast when a release ships #433.
    if result is None:
        raise RuntimeError("nk.add returned None")
    return cast("NDArray[np.float16]", np.asarray(result).reshape(img.shape))


def _numkong_float16_scale(
    img: NDArray[np.float16],
    scalar: float,
    operation: Literal["add", "multiply"],
    *,
    out: NDArray[np.float16] | None = None,
) -> NDArray[np.float16] | None:
    """Half-exact scalar add or multiply through ``nk.scale`` for contiguous storage.

    The caller has already checked the size region. Multiplication keeps NumKong's default
    bias so signed zeros match the NumPy and Torch routes.
    """
    if not img.flags.c_contiguous or (out is not None and not out.flags.c_contiguous):
        return None
    flat = img.reshape(-1)
    if out is not None:
        if operation == "add":
            nk.scale(flat, alpha=1.0, beta=scalar, out=out.reshape(-1))
        else:
            nk.scale(flat, alpha=scalar, out=out.reshape(-1))
        return out
    result = nk.scale(flat, alpha=1.0, beta=scalar) if operation == "add" else nk.scale(flat, alpha=scalar)
    # upstream: ashvardanian/NumKong#432 (open; draft PR #433): remove the guard and cast when a release ships #433.
    if result is None:
        raise RuntimeError("nk.scale returned None")
    return cast("NDArray[np.float16]", np.asarray(result).reshape(img.shape))


def _numkong_float16_single_channel_scale(
    img: NDArray[np.float16],
    value: object,
    operation: Literal["add", "multiply"],
    *,
    out: NDArray[np.float16] | None = None,
) -> NDArray[np.float16] | None:
    maximum = _NUMKONG_FLOAT16_ADD_MAX_ELEMENTS if operation == "add" else _NUMKONG_FLOAT16_MULTIPLY_MAX_ELEMENTS
    if (
        not _NUMKONG_FLOAT16_SCALAR_MIN_ELEMENTS <= img.size <= maximum
        or not img.flags.writeable
        or img.ndim != 3
        or img.shape[-1] != 1
        or not isinstance(value, np.ndarray)
        or value.ndim != 1
        or value.size != 1
    ):
        return None
    scalar = _half_exact_scalar(float(value[0]))
    return None if scalar is None else _numkong_float16_scale(img, scalar, operation, out=out)


def _float16_numpy_ufunc(
    img: NDArray[np.float16],
    value: float | np.ndarray,
    operation: Literal["add", "multiply", "power"],
    *,
    out: NDArray[np.float16] | None = None,
) -> NDArray[np.float16] | None:
    if isinstance(value, np.ndarray) and value.dtype not in _FLOAT32_COMPATIBLE_OPERAND_DTYPES:
        return None
    if not isinstance(value, np.ndarray) and abs(float(value)) > _FLOAT32_MAX:
        return None
    output = np.empty_like(img) if out is None else out
    with np.errstate(over="ignore", invalid="ignore"):
        _NUMPY_OPERATIONS[operation](img, value, dtype=np.float32, out=output, casting="unsafe")
    return output


def _uint8_lut_table(
    value: float | np.ndarray,
    operation: Literal["add", "multiply", "power"],
) -> NDArray[np.uint8]:
    operand = np.asarray(np.trunc(value) if operation == "add" else value, dtype=np.float32)
    if operand.ndim:
        domain = _UINT8_DOMAIN_FLOAT32_COL
        operand = operand.reshape(1, 1, -1)
    else:
        domain = _UINT8_DOMAIN_FLOAT32
    return clip(_NUMPY_OPERATIONS[operation](domain, operand), np.uint8)


def _apply_lut(
    img: NDArray[np.uint8],
    value: float | np.ndarray,
    operation: Literal["add", "multiply", "power"],
    *,
    out: NDArray[np.uint8] | None = None,
) -> NDArray[np.uint8]:
    return _apply_uint8_lut(img, _uint8_lut_table(value, operation), out=out)


def _prepare_array_value(
    img: NDArray[np.uint8],
    value: np.ndarray,
    operation: Literal["add", "multiply"],
) -> np.ndarray:
    if value.dtype == np.float64:
        value = value.astype(np.float32, copy=False)
    if value.ndim == 1:
        value = value.reshape(1, 1, -1)
    value = np.broadcast_to(value, img.shape)
    if operation == "add":
        if np.all(value >= 0):
            return cast(
                "np.ndarray",
                clip(cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]", value), np.dtype(np.uint8)),
            )
        return cast("np.ndarray", np.trunc(value).astype(np.float32, copy=False))
    return value


def _prepare_numpy_value(value: ValueType | np.floating[Any]) -> _PreparedValue:
    if isinstance(value, np.ndarray):
        if value.dtype in _FLOAT32_COMPATIBLE_OPERAND_DTYPES or np.result_type(np.float32, value.dtype) == np.float32:
            return value
        try:
            with np.errstate(over="raise"):
                return value.astype(np.float32, copy=False)
        except FloatingPointError:
            # Preserve finite values outside the float32 range until after the
            # arithmetic. Narrowing them first would turn them into infinities
            # and make otherwise defined operations such as 0 * 1e40 return NaN.
            return value
    if isinstance(value, np.floating):
        try:
            with np.errstate(over="raise"):
                return np.float32(value)
        except FloatingPointError:
            pass
    elif isinstance(value, float) and math.isfinite(value) and not -_FLOAT32_MAX <= value <= _FLOAT32_MAX:
        value = np.float64(value)
    return value


def _apply_numpy(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: ValueType | np.floating[Any],
    operation: Literal["add", "multiply", "power"],
    *,
    out: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    prepared = _prepare_numpy_value(value)
    ufunc = _NUMPY_OPERATIONS[operation]
    if out is not None and np.result_type(np.float32, prepared) == np.dtype(np.float32):
        ufunc(_cast_float_numpy(img, np.float32), prepared, out=out)
        return out
    result = ufunc(_cast_float_numpy(img, np.float32), prepared)
    if out is not None:
        with np.errstate(over="ignore"):
            np.copyto(out, result)
        return out
    if result.dtype == np.float32:
        return cast("NDArray[np.float32]", result)
    with np.errstate(over="ignore"):
        return cast("NDArray[np.float32]", result.astype(np.float32, copy=False))


def _numpy_pointwise(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: float | np.ndarray,
    operation: Literal["add", "multiply", "power"],
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    if _is_float16_image(img):
        destination = cast("NDArray[np.float16] | None", out)
        result = _float16_numpy_ufunc(img, value, operation, out=destination)
        if result is not None:
            return result
        return _cast_float_numpy(_apply_numpy(img, value, operation), np.float16, out=destination)
    return _apply_numpy(img, value, operation, out=cast("NDArray[np.float32] | None", out))


def _multiply_uint8_opencv(
    img: NDArray[np.uint8],
    value: np.ndarray,
    *,
    out: NDArray[np.uint8] | None = None,
) -> NDArray[np.uint8]:
    prepared = _prepare_array_value(img, value, "multiply")
    if prepared.dtype == np.uint8 and (out is None or out.flags.c_contiguous):
        # Integer products are exact, so CV_8U saturation equals the truncating float clip.
        dst = None if out is None else _opencv_elementwise_view(out)
        result_u8 = cv2.multiply(_opencv_elementwise_view(img), _opencv_elementwise_view(prepared), dst=dst)
        return cast("NDArray[np.uint8]", result_u8.reshape(img.shape) if out is None else out)
    operand = prepared.astype(np.float32, copy=False)
    product = cv2.multiply(_opencv_elementwise_view(img), _opencv_elementwise_view(operand), dtype=cv2.CV_32F)
    result = cast("NDArray[np.float32]", product.reshape(img.shape))
    return clip(result, np.uint8, out=out)


def _multiply_scalar(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: float,
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    if _is_uint8_image(img):
        destination_u8 = cast("NDArray[np.uint8] | None", out)
        if (
            # OpenCV reads a one-element array as a scalar.
            1 < img.size <= _UINT8_INTEGER_MULTIPLY_MAX_ELEMENTS
            and -_UINT8_INTEGER_MULTIPLY_MAX_SCALAR <= value <= _UINT8_INTEGER_MULTIPLY_MAX_SCALAR
            and float(value).is_integer()
            and img.flags.c_contiguous
            and (destination_u8 is None or destination_u8.flags.c_contiguous)
        ):
            # Small images: saturating integer multiply beats the LUT's table build.
            rows = img.reshape(-1, img.shape[-2] * img.shape[-1])
            dst = None if destination_u8 is None else destination_u8.reshape(rows.shape)
            result = cv2.multiply(rows, int(value), dst=dst)
            return cast("NDArray[np.uint8]", result.reshape(img.shape) if destination_u8 is None else destination_u8)
        return _apply_lut(img, value, "multiply", out=destination_u8)
    if _is_float16_image(img):
        destination = cast("NDArray[np.float16] | None", out)
        float16_result: NDArray[np.float16] | None = None
        if _NUMKONG_FLOAT16_SCALAR_MIN_ELEMENTS <= img.size <= _NUMKONG_FLOAT16_MULTIPLY_MAX_ELEMENTS:
            scalar = _half_exact_scalar(value)
            float16_result = (
                None if scalar is None else _numkong_float16_scale(img, scalar, "multiply", out=destination)
            )
        if float16_result is None:
            float16_result = float16_pointwise_torch(
                img,
                "multiply",
                value,
                minimum_elements=_TORCH_FLOAT16_MIN_ELEMENTS,
                out=destination,
            )
        if float16_result is not None:
            return float16_result
    return _numpy_pointwise(img, value, "multiply", out=out)


def _float32_channel_vector(
    img: NDArray[np.float32],
    value: np.ndarray,
    operation: Literal["add", "multiply"],
    out: NDArray[np.float32] | None,
) -> NDArray[np.float32] | None:
    """Apply a float32 channel vector to a contiguous C>1 image without broadcasting over the channel axis.

    Up to four channels use one OpenCV scalar call; more channels use a row-tiled ufunc.
    """
    channels = img.shape[-1]
    if value.dtype != np.float32 or not img.flags.c_contiguous or (out is not None and not out.flags.c_contiguous):
        return None
    width = img.shape[-2]
    if channels <= MAX_OPENCV_WORKING_CHANNELS:
        pixels = img.reshape(-1, width, channels)
        scalar = (*value.tolist(), *(0.0,) * (MAX_OPENCV_WORKING_CHANNELS - channels))
        operate = cv2.add if operation == "add" else cv2.multiply
        result = operate(pixels, scalar, dst=None if out is None else out.reshape(pixels.shape))
        return out if out is not None else cast("NDArray[np.float32]", result.reshape(img.shape))
    rows = img.reshape(-1, width * channels)
    output = np.empty_like(rows) if out is None else out.reshape(rows.shape)
    _NUMPY_OPERATIONS[operation](rows, np.tile(value, width), out=output)
    return out if out is not None else output.reshape(img.shape)


def _numpy_channel_vector(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: np.ndarray,
    operation: Literal["add", "multiply"],
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    if img.dtype == np.float32 and img.shape[-1] != 1:
        result = _float32_channel_vector(
            cast("NDArray[np.float32]", img),
            value,
            operation,
            cast("NDArray[np.float32] | None", out),
        )
        if result is not None:
            return result
    return _numpy_pointwise(img, value, operation, out=out)


def _float16_numpy_channel_vector(
    img: NDArray[np.float16],
    value: np.ndarray,
    operation: Literal["add", "multiply"],
    *,
    out: NDArray[np.float16] | None,
) -> NDArray[np.float16]:
    """Apply a channel vector to contiguous C>1 half images through one tiled float32 row ufunc."""
    channels = img.shape[-1]
    if (
        channels == 1
        or not img.flags.c_contiguous
        or (out is not None and not out.flags.c_contiguous)
        or value.dtype not in _FLOAT32_COMPATIBLE_OPERAND_DTYPES
    ):
        return cast("NDArray[np.float16]", _numpy_pointwise(img, value, operation, out=out))
    width = img.shape[-2]
    rows = img.reshape(-1, width * channels)
    output = np.empty_like(rows) if out is None else out.reshape(rows.shape)
    with np.errstate(over="ignore", invalid="ignore"):
        _NUMPY_OPERATIONS[operation](rows, np.tile(value, width), dtype=np.float32, out=output, casting="unsafe")
    return out if out is not None else output.reshape(img.shape)


def _multiply_channels(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: np.ndarray,
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    if _is_uint8_image(img):
        return _apply_lut(img, value, "multiply", out=cast("NDArray[np.uint8] | None", out))
    if _is_float16_image(img):
        destination = cast("NDArray[np.float16] | None", out)
        result = _opencv_float16_three_channel_vector(img, value, "multiply", out=destination)
        if result is None:
            result = _torch_float16_row_vector(img, value, "multiply", out=destination)
        if result is None:
            result = _opencv_float16_c9_multiply_vector(img, value, out=destination)
        if result is None and _numpy_float16_c9_vector_eligible(img, value):
            return _float16_numpy_channel_vector(img, value, "multiply", out=destination)
        if result is None:
            result = _numkong_float16_single_channel_scale(img, value, "multiply", out=destination)
        if result is None:
            result = float16_pointwise_torch(
                img,
                "multiply",
                value,
                minimum_elements=_TORCH_FLOAT16_MIN_ELEMENTS,
                out=destination,
            )
        return result if result is not None else _float16_numpy_channel_vector(img, value, "multiply", out=destination)
    return _numpy_channel_vector(img, value, "multiply", out)


def _multiply_field(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: np.ndarray,
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    if _is_uint8_image(img):
        return _multiply_uint8_opencv(img, value, out=cast("NDArray[np.uint8] | None", out))
    if _is_float16_image(img) and not (value.dtype == np.float32 and value.ndim == img.ndim):
        result = float16_pointwise_torch(
            img,
            "multiply",
            value,
            minimum_elements=_TORCH_FLOAT16_MIN_ELEMENTS,
            out=cast("NDArray[np.float16] | None", out),
        )
        if result is not None:
            return result
    return _numpy_pointwise(img, value, "multiply", out=out)


def _prepare_pointwise_operand(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: ValueType,
) -> float | np.ndarray:
    channels = get_num_channels(img)
    if isinstance(value, np.ndarray) and value.ndim == 1 and len(value) == channels:
        return value
    return convert_value(value, channels)


@overload
def multiply(
    img: NDArray[np.uint8],
    value: ValueType,
    *,
    out: NDArray[np.uint8] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.uint8]: ...


@overload
def multiply(
    img: NDArray[np.float16],
    value: ValueType,
    *,
    out: NDArray[np.float16] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.float16]: ...


@overload
def multiply(
    img: NDArray[np.float32],
    value: ValueType,
    *,
    out: NDArray[np.float32] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.float32]: ...


@overload
def multiply(
    img: torch.Tensor,
    value: ValueType | torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    layout: TensorLayout,
) -> torch.Tensor: ...


def multiply(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor,
    value: ValueType | torch.Tensor,
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor:
    """Multiply by a scalar, channel vector or broadcastable field.

    Without ``out``, input storage is unchanged; views and identity are allowed.
    A supplied writable output has the input shape, dtype, container and layout and is returned
    by identity. Exact image/field aliases are supported; other overlaps, including broadcast
    controls sharing output storage, are outside the caller-validated contract.
    NumPy uses channel-last images, batches and volumes. Tensor calls require an explicit layout.
    Uint8 saturates to [0, 255]; floating results keep their raw numeric range.
    """
    if isinstance(img, torch.Tensor):
        tensor_out = cast("torch.Tensor | None", out)
        if (
            isinstance(value, torch.Tensor)
            and value.ndim == img.ndim
            and value.dtype == img.dtype
            and img.dtype in (torch.float16, torch.float32)
        ):
            return torch.mul(img, value) if tensor_out is None else torch.mul(img, value, out=tensor_out)
        direct = _tensor_direct_float32(img, value, "multiply", layout, out=tensor_out)
        return direct if direct is not None else _tensor_pointwise(img, value, "multiply", layout, out=tensor_out)
    destination = cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None", out)
    value = _prepare_pointwise_operand(img, cast("ValueType", value))
    if img.size == 0:
        return img if destination is None else destination
    if isinstance(value, np.ndarray) and img.dtype == np.uint8 and value.dtype == np.uint8 and value.shape == (1,):
        value = int(value[0])
    if isinstance(value, (float, int)):
        return _multiply_scalar(img, value, out=destination)
    return (
        _multiply_channels(img, value, out=destination)
        if value.ndim == 1
        else _multiply_field(img, value, out=destination)
    )


def _add_shared_uint8_rgb(
    img: NDArray[np.uint8],
    value: NDArray[np.float32],
    out: NDArray[np.uint8] | None,
) -> NDArray[np.uint8] | None:
    # Mixed-depth addition uses a signed integer intermediate.
    low, high = np.min(value), np.max(value)
    if not (low >= -(2**30) and high < 2**30):
        return None
    # int16 holds the truncated field exactly; clipping a wider field first saturates the same.
    wide = low < -(2**15) or high >= 2**15
    result = np.empty(img.shape, dtype=np.uint8) if out is None else out
    # A band is at most half the image, so the temporary operands stay below one float32 plane plus one uint8 plane.
    rows = max(1, min(img.shape[0] // 2, _SHARED_ADD_BAND_PIXELS // img.shape[1]))
    for start in range(0, img.shape[0], rows):
        band = slice(start, start + rows)
        field = value[band]
        operand = (field.clip(-255, 255) if wide else field).astype(np.int16)
        cv2.add(img[band], cv2.merge((operand, operand, operand)), dst=result[band], dtype=cv2.CV_8U)
    return result


def _add_uint8_scalar(
    img: NDArray[np.uint8],
    value: float,
    *,
    out: NDArray[np.uint8] | None,
) -> NDArray[np.uint8]:
    # One saturating pass over all channels; int() truncates like the channel-vector LUT.
    offset = int(value)
    if img.size == 1:
        # OpenCV reads a 1x1 array as the scalar operand and returns a 4x1 result.
        result = np.empty(img.shape, dtype=np.uint8) if out is None else out
        result.fill(min(max(img.item() + offset, 0), 255))
        return result
    rows = img.reshape(-1, img.shape[-2] * img.shape[-1])
    operation = cv2.add if offset >= 0 else cv2.subtract
    if out is not None and out.flags.c_contiguous:
        operation(rows, abs(offset), dst=out.reshape(rows.shape))
        return out
    result = cast("NDArray[np.uint8]", operation(rows, abs(offset)).reshape(img.shape))
    if out is None:
        return result
    np.copyto(out, result)
    return out


def _add_uint8_opencv(
    img: NDArray[np.uint8],
    value: np.ndarray,
    *,
    out: NDArray[np.uint8] | None = None,
) -> NDArray[np.uint8]:
    if (
        isinstance(value, np.ndarray)
        and value.dtype == np.float32
        and value.ndim == 3
        and img.ndim == 3
        and img.shape[-1] == NUM_RGB_CHANNELS
        and img.size >= 4_096 * NUM_RGB_CHANNELS
        and img.strides[1:] == (NUM_RGB_CHANNELS, 1)
        and img.strides[0] >= img.shape[1] * NUM_RGB_CHANNELS
        and (out is None or out.flags.c_contiguous)
        and value.shape[:2] == img.shape[:2]
        and (value.shape[-1] == 1 or (value.shape[-1] == NUM_RGB_CHANNELS and value.strides[-1] == 0))
    ):
        shared = _add_shared_uint8_rgb(img, value[..., 0], out)
        if shared is not None:
            return shared

    prepared = _prepare_array_value(img, value, "add")
    if prepared.dtype != np.uint8:
        operand: Any = prepared.astype(np.float32, copy=False)
        if (
            prepared.dtype == np.float32
            and img.ndim == 3
            and img.size >= _MIXED_UINT8_ADD_MIN_ELEMENTS
            and img.strides[-1] == 1
            and img.strides[-2] == img.shape[-1]
            and img.strides[0] >= img.shape[1] * img.shape[-1]
            and (out is None or out.flags.c_contiguous)
            and np.min(operand) >= -(2**30)
            and np.max(operand) < 2**30
        ):
            # The operand is truncated already. Explicit dtype enables mixed-depth addition.
            destination = None if out is None else out.reshape(-1).reshape(img.shape)
            result = cv2.add(
                _opencv_elementwise_view(img),
                _opencv_elementwise_view(operand),
                dst=None if destination is None else _opencv_elementwise_view(destination),
                dtype=cv2.CV_8U,
            )
            return cast("NDArray[np.uint8]", result.reshape(img.shape) if out is None else out)
        total = cv2.add(_opencv_elementwise_view(img.astype(np.float32)), _opencv_elementwise_view(operand))
        float_result = cast("NDArray[np.float32]", total.reshape(img.shape))
        return clip(float_result, np.uint8, out=out)
    if out is not None and not out.flags.c_contiguous:
        np.copyto(out, _add_uint8_opencv(img, value))
        return out
    destination = None if out is None else out.reshape(-1).reshape(img.shape)
    value_cv2: Any = _opencv_elementwise_view(prepared)
    dst = None if destination is None else _opencv_elementwise_view(destination)
    result = cv2.add(_opencv_elementwise_view(img), value_cv2, dst=dst).reshape(img.shape)
    return cast("NDArray[np.uint8]", result) if out is None else out


def _add_scalar(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: float,
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    if value == 0:
        if out is not None:
            np.copyto(out, img)
        return img if out is None else out
    if _is_uint8_image(img):
        return _add_uint8_scalar(img, value, out=cast("NDArray[np.uint8] | None", out))
    if _is_float32_image(img) and math.isfinite(float(value)) and abs(float(value)) <= _FLOAT32_MAX:
        return cast(
            "NDArray[np.float32]",
            np.add(img, np.float32(value), out=cast("NDArray[np.float32] | None", out)),
        )
    if _is_float16_image(img):
        result = float16_pointwise_torch(
            img,
            "add",
            value,
            minimum_elements=_TORCH_FLOAT16_MIN_ELEMENTS,
            out=cast("NDArray[np.float16] | None", out),
        )
        if result is not None:
            return result
    return _numpy_pointwise(img, value, "add", out=out)


def _uint8_rgb_rows(img: NDArray[np.uint8]) -> NDArray[np.uint8] | None:
    """View a contiguous or row-padded RGB image as one (rows, W, 3) OpenCV matrix."""
    if img.ndim == 3 and img.strides[1:] == (NUM_RGB_CHANNELS, 1) and img.strides[0] >= img.shape[1] * NUM_RGB_CHANNELS:
        return img
    return img.reshape(-1, img.shape[-2], NUM_RGB_CHANNELS) if img.flags.c_contiguous else None


def _add_channels(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: np.ndarray,
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    if _is_uint8_image(img):
        destination_u8 = cast("NDArray[np.uint8] | None", out)
        if (
            img.ndim >= 3
            and img.shape[-1] == NUM_RGB_CHANNELS
            and (destination_u8 is None or destination_u8.flags.c_contiguous)
        ):
            # Truncation matches the LUT. OpenCV is slow with negative controls, so those use the LUT.
            red, green, blue = map(float, np.trunc(value))
            rows = _uint8_rgb_rows(img) if 0 <= red <= 255 and 0 <= green <= 255 and 0 <= blue <= 255 else None
            if rows is not None:
                dst = None if destination_u8 is None else destination_u8.reshape(rows.shape)
                shifted = cv2.add(rows, (int(red), int(green), int(blue), 0), dst=dst)
                return cast(
                    "NDArray[np.uint8]",
                    shifted.reshape(img.shape) if destination_u8 is None else destination_u8,
                )
        return _apply_lut(img, value, "add", out=destination_u8)
    if _is_float16_image(img):
        destination = cast("NDArray[np.float16] | None", out)
        result = _opencv_float16_three_channel_vector(img, value, "add", out=destination)
        if result is None:
            result = _torch_float16_row_vector(img, value, "add", out=destination)
        if result is None:
            result = _numkong_float16_c9_add_channels(img, value, out=destination)
        if result is None and _numpy_float16_c9_vector_eligible(img, value):
            return _float16_numpy_channel_vector(img, value, "add", out=destination)
        if result is None:
            result = _numkong_float16_single_channel_scale(img, value, "add", out=destination)
        if result is None:
            result = float16_pointwise_torch(
                img,
                "add",
                value,
                minimum_elements=_TORCH_FLOAT16_MIN_ELEMENTS,
                out=destination,
            )
        return result if result is not None else _float16_numpy_channel_vector(img, value, "add", out=destination)
    return _numpy_channel_vector(img, value, "add", out)


def _add_field(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: np.ndarray,
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    if _is_uint8_image(img):
        destination_u8 = cast("NDArray[np.uint8] | None", out)
        if value.shape == img.shape and value.dtype == img.dtype:
            if (
                img.flags.c_contiguous
                and value.flags.c_contiguous
                and (destination_u8 is None or destination_u8.flags.c_contiguous)
            ):
                rows = (-1, img.shape[-2] * img.shape[-1])
                dst = None if destination_u8 is None else destination_u8.reshape(rows)
                result = cv2.add(img.reshape(rows), value.reshape(rows), dst=dst)
                return cast(
                    "NDArray[np.uint8]",
                    result.reshape(img.shape) if destination_u8 is None else destination_u8,
                )
            return _blend_numkong(img, 1.0, value, 1.0, out=destination_u8)
        return _add_uint8_opencv(img, value, out=destination_u8)
    if (
        _is_float16_image(img)
        and _NUMKONG_NEON_HALF
        and img.ndim >= 3
        and img.flags.c_contiguous
        and img.size >= _NUMKONG_FLOAT16_MIN_ELEMENTS
        and value.dtype == np.float16
        and value.shape == img.shape
        and value.flags.c_contiguous
        and (out is None or out.flags.c_contiguous)
    ):
        destination_f16 = cast("NDArray[np.float16] | None", out)
        if destination_f16 is None:
            numkong_result = nk.add(img, value)
            # upstream: ashvardanian/NumKong#432 (open; draft PR #433): remove the guard and cast when #433 ships.
            if numkong_result is None:
                raise RuntimeError("nk.add returned None")
            numkong_output = cast("NDArray[np.float16]", np.asarray(numkong_result).reshape(img.shape))
        else:
            nk.add(img, value, out=destination_f16)
            numkong_output = destination_f16
        return cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]", numkong_output)
    if _is_float16_image(img) and not (value.dtype == np.float32 and value.ndim == img.ndim):
        torch_result = float16_pointwise_torch(
            img,
            "add",
            value,
            minimum_elements=_TORCH_FLOAT16_MIN_ELEMENTS,
            out=cast("NDArray[np.float16] | None", out),
        )
        if torch_result is not None:
            return torch_result
    return _numpy_pointwise(img, value, "add", out=out)


def _add_numpy_fast_path(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: ValueType,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None:
    if (
        img.size
        and img.dtype == np.float32
        and isinstance(value, np.ndarray)
        and value.dtype == np.float32
        and value.shape == img.shape
    ):
        return cast(
            "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
            np.add(img, value, out=cast("NDArray[np.float32] | None", out)),
        )
    if (
        img.size
        and img.dtype == np.uint8
        and isinstance(value, np.ndarray)
        and value.dtype == np.uint8
        and img.ndim == 3
        and img.shape[-1] == 1
        and value.shape == img.shape
        and img.flags.c_contiguous
        and value.flags.c_contiguous
        and (out is None or out.flags.c_contiguous)
    ):
        result = cv2.add(img, value, dst=cast("NDArray[np.uint8] | None", out))
        return cast("NDArray[np.uint8]", result.reshape(img.shape) if out is None else out)
    return None


def _add_numkong_float16_scalar(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: float | None,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None:
    if (
        value is None
        or value == 0
        or not _NUMKONG_FLOAT16_SCALAR_MIN_ELEMENTS <= img.size <= _NUMKONG_FLOAT16_ADD_MAX_ELEMENTS
        or not _is_float16_image(img)
        or img.ndim < 3
    ):
        return None
    scalar = _half_exact_scalar(value)
    if scalar is None:
        return None
    return _numkong_float16_scale(img, scalar, "add", out=cast("NDArray[np.float16] | None", out))


def _add_numpy(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    value: ValueType,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    raw_scalar: float | None = None
    if isinstance(value, (float, int, np.floating)) or (isinstance(value, np.ndarray) and value.shape == ()):
        raw_scalar = float(value)

    fast_result = _add_numpy_fast_path(img, value, out)
    if fast_result is not None:
        return fast_result

    value = _prepare_pointwise_operand(img, value)
    if img.size == 0:
        return img if out is None else out
    if isinstance(value, np.ndarray) and img.dtype == np.uint8 and value.dtype == np.uint8 and value.shape == (1,):
        value = int(value[0])

    numkong_result = _add_numkong_float16_scalar(img, raw_scalar, out)
    if numkong_result is not None:
        return numkong_result

    if isinstance(value, (float, int)):
        return _add_scalar(img, int(value) if img.dtype == np.uint8 else value, out=out)
    return _add_channels(img, value, out=out) if value.ndim == 1 else _add_field(img, value, out=out)


@overload
def add(
    img: NDArray[np.uint8],
    value: ValueType,
    *,
    out: NDArray[np.uint8] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.uint8]: ...


@overload
def add(
    img: NDArray[np.float16],
    value: ValueType,
    *,
    out: NDArray[np.float16] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.float16]: ...


@overload
def add(
    img: NDArray[np.float32],
    value: ValueType,
    *,
    out: NDArray[np.float32] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.float32]: ...


@overload
def add(
    img: torch.Tensor,
    value: ValueType | torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    layout: TensorLayout,
) -> torch.Tensor: ...


def add(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor,
    value: ValueType | torch.Tensor,
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor:
    """Add a scalar, channel vector or broadcastable field.

    Without ``out``, input storage is unchanged; views and identity are allowed.
    A supplied writable output has the input shape, dtype, container and layout and is returned
    by identity. Exact image/field aliases are supported; other overlaps, including broadcast
    controls sharing output storage, are outside the caller-validated contract.
    NumPy uses channel-last images, batches and volumes. Tensor calls require an explicit layout.
    Uint8 saturates to [0, 255]; floating results keep their raw numeric range.
    """
    if isinstance(img, torch.Tensor):
        tensor_out = cast("torch.Tensor | None", out)
        if isinstance(value, torch.Tensor) and value.ndim == img.ndim and img.dtype in (torch.float16, torch.float32):
            result = torch.add(img, value) if tensor_out is None else torch.add(img, value, out=tensor_out)
            return result if result.dtype == img.dtype else result.to(img.dtype)
        direct = _tensor_direct_float32(img, value, "add", layout, out=tensor_out)
        return direct if direct is not None else _tensor_pointwise(img, value, "add", layout, out=tensor_out)
    return _add_numpy(
        img,
        cast("ValueType", value),
        cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None", out),
    )


def _power_opencv(
    img: NDArray[np.float16] | NDArray[np.float32],
    exponent: float,
    *,
    out: NDArray[np.float16] | NDArray[np.float32] | None,
) -> NDArray[np.float16] | NDArray[np.float32]:
    # OpenCV treats powers within double epsilon of zero as zero.
    if abs(exponent) < sys.float_info.epsilon:
        if out is None:
            return np.ones(img.shape, dtype=img.dtype)
        out.fill(1)
        return out
    if _is_float16_image(img):
        working = _opencv_elementwise_view(_cast_float_numpy(img, np.float32))
        result = cast("NDArray[np.float32]", cv2.pow(working, exponent).reshape(img.shape))
        return _cast_float_numpy(result, np.float16, out=cast("NDArray[np.float16] | None", out))
    if out is None:
        return cast("NDArray[np.float32]", cv2.pow(_opencv_elementwise_view(img), exponent).reshape(img.shape))
    if out.flags.c_contiguous and out is not img:
        source = img.reshape(-1) if img.flags.c_contiguous else _opencv_elementwise_view(img)
        cv2.pow(source, exponent, dst=out.reshape(-1).reshape(source.shape))
    else:
        # Allocating and copying beats OpenCV's exact-alias power kernel on the measured ARM64 route.
        np.copyto(out, cv2.pow(_opencv_elementwise_view(img), exponent).reshape(img.shape))
    return out


def _power_tensor(
    img: torch.Tensor,
    exponent: ValueType | torch.Tensor,
    layout: TensorLayout | None,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    parameter = tensor_operand_to_numpy(exponent, layout)
    if img.dtype == torch.uint8 and np.ndim(parameter) == 0:
        return _tensor_shared_uint8_lut(img, _uint8_lut_table(float(parameter), "power"), out=out)
    image_view = tensor_to_numpy_channel_last(img, layout)
    output_view = None
    if out is not None:
        output_view = image_view if out is img else tensor_to_numpy_channel_last(out, layout)
    result = power(image_view, parameter, out=output_view)
    return numpy_to_tensor_layout(result, cast("TensorLayout", layout)) if out is None else out


@overload
def power(
    img: NDArray[np.uint8],
    exponent: ValueType,
    *,
    out: NDArray[np.uint8] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.uint8]: ...


@overload
def power(
    img: NDArray[np.float16],
    exponent: ValueType,
    *,
    out: NDArray[np.float16] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.float16]: ...


@overload
def power(
    img: NDArray[np.float32],
    exponent: ValueType,
    *,
    out: NDArray[np.float32] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.float32]: ...


@overload
def power(
    img: torch.Tensor,
    exponent: ValueType | torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    layout: TensorLayout,
) -> torch.Tensor: ...


def power(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor,
    exponent: ValueType | torch.Tensor,
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor:
    """Raise pixels to a power, preserving shape, dtype and container.

    Uint8 scalar/channel exponents use clipped float32 lookup tables and truncate to uint8.
    Floating scalar exponents use OpenCV; half results compute in float32 and round once.
    Floating channel/field exponents use the measured NumPy or eager CPU half Torch route.

    Args:
        img: Channel-last NumPy image, batch or volume, or a CPU Tensor in the declared layout.
        exponent: Scalar or channel vector; floating inputs also accept a broadcastable field.
        out: Optional writable destination with the input shape, dtype, container and layout.
            Exact input aliasing is supported; other overlaps are outside the caller-validated contract.
        layout: Required for channel-first Tensor inputs; selects CHW, NCHW, CDHW, or NCDHW.

    Returns:
        The supplied destination by identity. Without ``out``, input storage is unchanged;
        empty inputs may reuse their storage.
        Uint8 saturates to [0, 255]; floating results preserve their raw numeric range.
    """
    if isinstance(img, torch.Tensor):
        return _power_tensor(img, exponent, layout, out=cast("torch.Tensor | None", out))

    num_channels = get_num_channels(img)
    if img.size == 0:
        return img if out is None else out
    exponent = convert_value(exponent, num_channels)
    if _is_uint8_image(img):
        return _apply_lut(img, exponent, "power", out=cast("NDArray[np.uint8] | None", out))

    output = cast("NDArray[np.float16] | NDArray[np.float32] | None", out)
    floating_image = cast("NDArray[np.float16] | NDArray[np.float32]", img)
    if isinstance(exponent, (float, int)):
        return _power_opencv(floating_image, float(exponent), out=output)

    if _is_float16_image(img):
        torch_result = float16_pointwise_torch(
            img,
            "power",
            exponent,
            minimum_elements=_TORCH_FLOAT16_MIN_ELEMENTS,
            out=cast("NDArray[np.float16] | None", output),
        )
        if torch_result is not None:
            return torch_result
    return _numpy_pointwise(floating_image, exponent, "power", out=output)


def _torch_half_control(
    value: ValueType | torch.Tensor,
    image: torch.Tensor,
    layout: TensorLayout,
) -> torch.Tensor | float | None:
    operand = tensor_operand_to_numpy(value, layout)
    if isinstance(operand, np.ndarray):
        if operand.ndim == 0:
            operand = operand.item()
        elif operand.ndim == 1 and operand.size == get_num_channels(image, layout=layout):
            with np.errstate(over="ignore", invalid="ignore"):
                half = operand.astype(np.float16)
            if not np.array_equal(operand.astype(np.float64), half.astype(np.float64)):
                return None
            channel_axis = _TENSOR_CHANNEL_AXES[layout]
            broadcast_shape = [1] * image.ndim
            broadcast_shape[channel_axis] = operand.size
            return torch.from_numpy(np.array(half, copy=True)).reshape(broadcast_shape)
        else:
            return None

    return float(operand)


def _torch_half_pointwise_tensor(
    image: torch.Tensor,
    value: ValueType | torch.Tensor,
    layout: TensorLayout | None,
    operation: Literal["add", "multiply"],
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if (
        layout is None
        or image.dtype != torch.float16
        or not image.is_contiguous()
        or image.numel() < _TORCH_FLOAT16_MIN_ELEMENTS
    ):
        return None
    control = _torch_half_control(value, image, layout)
    if control is None:
        return None
    return torch.add(image, control, out=out) if operation == "add" else torch.mul(image, control, out=out)


def _tensor_direct_float32(
    image: torch.Tensor,
    value: ValueType | torch.Tensor,
    operation: Literal["add", "multiply"],
    layout: TensorLayout | None,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor | None:
    """Apply a scalar or channel vector to a float32 Tensor with one Torch op where it beats the NumPy bridge."""
    if image.dtype != torch.float32 or image.numel() > (
        _TENSOR_DIRECT_FLOAT32_MAX_ELEMENTS if out is None else _TENSOR_DIRECT_FLOAT32_OUT_MAX_ELEMENTS
    ):
        return None
    control: torch.Tensor | float
    if isinstance(value, (float, int)):
        control = float(value)
        if not -_FLOAT32_MAX <= control <= _FLOAT32_MAX or (operation == "add" and control == 0):
            return None
    elif layout is not None and isinstance(value, np.ndarray) and value.dtype == np.float32 and value.ndim == 1:
        if not value.flags.writeable or value.strides[0] < 0:
            # ``torch.from_numpy`` warns on read-only storage and rejects negative strides.
            return None
        shape = [1] * image.ndim
        shape[_TENSOR_CHANNEL_AXES[layout]] = value.size
        control = torch.from_numpy(value).reshape(shape)
    else:
        return None
    if not image.is_contiguous() or (out is not None and not out.is_contiguous()):
        return None
    return torch.add(image, control, out=out) if operation == "add" else torch.mul(image, control, out=out)


def _tensor_pointwise(
    image: torch.Tensor,
    value: ValueType | torch.Tensor,
    operation: Literal["add", "multiply"],
    layout: TensorLayout | None,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    operand = tensor_operand_to_numpy(value, layout)
    if operation == "add" and np.asarray(operand).ndim == 0 and float(operand) == 0.0:
        if out is not None:
            out.copy_(image)
            return out
        return image
    if image.dtype == torch.uint8 and np.ndim(operand) == 0:
        # A shared table translates the storage directly; channel-last views would repack it.
        return _tensor_shared_uint8_lut(image, _uint8_lut_table(float(operand), operation), out=out)
    half_result = _torch_half_pointwise_tensor(image, operand, layout, operation, out=out)
    if half_result is not None:
        return half_result
    image_view = tensor_to_numpy_channel_last(image, layout)
    destination = None if out is None else image_view if out is image else tensor_to_numpy_channel_last(out, layout)
    numpy_operation = add if operation == "add" else multiply
    result_array = numpy_operation(image_view, operand, out=destination)
    if out is not None:
        return out
    return image if result_array is image_view else numpy_to_tensor_layout(result_array, cast("TensorLayout", layout))


def _is_all_zero_param(x: _PreparedValue) -> bool:
    if isinstance(x, np.ndarray):
        if x.flags.c_contiguous and np.any(x.reshape(-1)[:256]):
            return False
        return not np.any(x)
    return float(x) == 0.0


def _multiply_add_numpy(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    factor: ValueType,
    value: ValueType,
) -> NDArray[np.float32]:
    img_f = _cast_float_numpy(img, np.float32)
    factor_prepared = _prepare_numpy_value(factor)
    value_prepared = _prepare_numpy_value(value)

    if not isinstance(factor_prepared, np.ndarray) and not isinstance(value_prepared, np.ndarray):
        if factor_prepared == 0.0 and value_prepared == 0.0:
            return np.zeros_like(img_f, dtype=np.float32)
        if factor_prepared == 1.0 and value_prepared == 0.0:
            return img_f

    n_dim = img_f.ndim
    c = int(img_f.shape[-1])
    f_b = _broadcast_channel_vector(factor_prepared, n_dim, c)
    v_b = _broadcast_channel_vector(value_prepared, n_dim, c)

    multiply_result = np.zeros_like(img_f) if _is_all_zero_param(f_b) else np.multiply(img_f, cast("Any", f_b))
    if not _is_all_zero_param(v_b):
        if multiply_result.dtype == np.float32 and (
            not isinstance(v_b, np.ndarray)
            or (
                v_b.dtype == np.float32
                and np.broadcast_shapes(multiply_result.shape, v_b.shape) == multiply_result.shape
            )
        ):
            np.add(multiply_result, cast("Any", v_b), out=multiply_result)
        else:
            multiply_result = np.add(multiply_result, cast("Any", v_b))
    if multiply_result.dtype == np.float32:
        return cast("NDArray[np.float32]", multiply_result)
    with np.errstate(over="ignore"):
        return cast("NDArray[np.float32]", multiply_result.astype(np.float32, copy=False))


def _multiply_add_uint8_scalar_table(factor: float, value: float) -> NDArray[np.uint8]:
    return clip(_UINT8_DOMAIN_FLOAT32 * factor + value, np.uint8)


def _multiply_add_uint8_vector_table(factor: float | np.ndarray, value: float | np.ndarray) -> NDArray[np.uint8]:
    if isinstance(factor, np.ndarray) and factor.shape != ():
        factor = factor.reshape(1, 1, -1)
    if isinstance(value, np.ndarray) and value.shape != ():
        value = value.reshape(1, 1, -1)
    return clip(np.asarray(_UINT8_DOMAIN_FLOAT32_COL * factor + value, dtype=np.float32), np.uint8)


def _multiply_add_lut(
    img: NDArray[np.uint8],
    factor: float | np.ndarray,
    value: float | np.ndarray,
    *,
    out: NDArray[np.uint8] | None,
) -> NDArray[np.uint8]:
    if isinstance(factor, (float, int)) and isinstance(value, (float, int)):
        table = _multiply_add_uint8_scalar_table(factor, value)
    else:
        table = _multiply_add_uint8_vector_table(factor, value)
    return _apply_uint8_lut(img, table, out=out)


def _multiply_add_half(
    img: NDArray[np.float16],
    factor: float | np.ndarray,
    value: float | np.ndarray,
    *,
    out: NDArray[np.float16] | None,
) -> NDArray[np.float16]:
    numkong_factor = _half_exact_scalar(factor)
    numkong_value = _half_exact_scalar(value)
    if (
        _NUMKONG_NEON
        and img.flags.c_contiguous
        and img.size >= _NUMKONG_FLOAT16_MIN_ELEMENTS
        and numkong_factor is not None
        and numkong_value is not None
    ):
        return _scale_numkong(img, numkong_factor, numkong_value, out=out)
    if _MACOS_ARM64 and img.shape[-1] != 1 and (isinstance(factor, np.ndarray) or isinstance(value, np.ndarray)):
        rows_result = _multiply_add_float16_rows(img, factor, value, out=out)
        if rows_result is not None:
            return rows_result
    result = multiply_add_float16_torch(
        img,
        factor,
        value,
        minimum_elements=_TORCH_FLOAT16_COMPOUND_MIN_ELEMENTS,
        out=out,
    )
    if result is not None:
        return result
    if not _MACOS_ARM64 and img.shape[-1] != 1 and (isinstance(factor, np.ndarray) or isinstance(value, np.ndarray)):
        rows_result = _multiply_add_float16_rows(img, factor, value, out=out)
        if rows_result is not None:
            return rows_result
    target = (
        out if out is not None and not isinstance(value, np.ndarray) and not abs(float(value)) > _FLOAT32_MAX else None
    )
    product = _float16_numpy_ufunc(img, factor, "multiply", out=target)
    if product is not None:
        result = _float16_numpy_ufunc(product, value, "add", out=product if out is None else out)
        if result is not None:
            return result
    del product
    return _cast_float_numpy(_multiply_add_numpy(img, factor, value), np.float16, out=out)


def _multiply_add_float16_rows(
    image: NDArray[np.float16],
    factor: float | np.ndarray,
    value: float | np.ndarray,
    *,
    out: NDArray[np.float16] | None,
) -> NDArray[np.float16] | None:
    """Fuse channel-vector controls over contiguous C>1 half rows with two-rounding float32->float16 arithmetic."""
    channels = image.shape[-1]
    if not image.flags.c_contiguous or (out is not None and not out.flags.c_contiguous):
        return None
    width = image.shape[-2]
    tiled: list[float | np.ndarray] = []
    for control in (factor, value):
        if isinstance(control, np.ndarray):
            if control.dtype not in _FLOAT32_COMPATIBLE_OPERAND_DTYPES or control.shape != (channels,):
                return None
            tiled.append(np.tile(control, width))
        elif isinstance(control, (float, int)) and -_FLOAT32_MAX <= float(control) <= _FLOAT32_MAX:
            tiled.append(float(control))
        else:
            return None
    rows = image.reshape(-1, width * channels)
    output = np.empty_like(rows) if out is None else out.reshape(rows.shape)
    with np.errstate(over="ignore", invalid="ignore"):
        np.multiply(rows, cast("Any", tiled[0]), dtype=np.float32, out=output, casting="unsafe")
        np.add(output, cast("Any", tiled[1]), dtype=np.float32, out=output, casting="unsafe")
    return out if out is not None else output.reshape(image.shape)


def _multiply_add_float32_rows(
    image: NDArray[np.float32],
    factor: float | np.ndarray,
    value: float | np.ndarray,
    out: NDArray[np.float32] | None,
) -> NDArray[np.float32] | None:
    """Fuse channel-vector controls over contiguous C>1 rows; zero controls keep the exact legacy shortcuts."""
    channels = image.shape[-1]
    if not image.flags.c_contiguous or (out is not None and not out.flags.c_contiguous):
        return None
    width = image.shape[-2]
    tiled: list[float | np.ndarray] = []
    for control in (factor, value):
        if isinstance(control, np.ndarray):
            if control.dtype != np.float32 or control.shape != (channels,) or not control.any():
                return None
            tiled.append(np.tile(control, width))
        elif isinstance(control, (float, int)) and control != 0 and -_FLOAT32_MAX <= control <= _FLOAT32_MAX:
            tiled.append(control)
        else:
            return None
    rows = image.reshape(-1, width * channels)
    output = np.empty_like(rows) if out is None else out.reshape(rows.shape)
    np.multiply(rows, cast("Any", tiled[0]), out=output)
    np.add(output, cast("Any", tiled[1]), out=output)
    return out if out is not None else output.reshape(image.shape)


def _multiply_add_tensor_batch(
    img: torch.Tensor,
    factor: float | np.ndarray,
    value: float | np.ndarray,
    layout: TensorLayout,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    image = tensor_to_numpy_channel_last(img, layout)
    destination = None if out is None else image if out is img else tensor_to_numpy_channel_last(out, layout)
    results = []
    unchanged = True
    for index, item in enumerate(image):
        result = multiply_add(
            item,
            _batch_operand(factor, image, index),
            _batch_operand(value, image, index),
            out=None if destination is None else destination[index],
        )
        unchanged = unchanged and result is item
        results.append(result)
    if out is not None:
        return out
    return img if unchanged else numpy_to_tensor_layout(np.stack(results), layout)


def _multiply_add_scalar_batch_storage(
    img: torch.Tensor,
    factor: float | np.ndarray,
    value: float | np.ndarray,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor | None:
    """Run one fused ``nk.scale`` over a contiguous batch.

    Each item would otherwise reach the same elementwise NumKong kernel one call at a time, so the
    result is bit-identical. Large items would also copy their strided channel-last views before
    scaling and scatter the result into a strided output.
    """
    if (
        img.dtype != torch.float32
        or not isinstance(factor, (float, int))
        or not isinstance(value, (float, int))
        or not -_FLOAT32_MAX <= factor <= _FLOAT32_MAX
        or not -_FLOAT32_MAX <= value <= _FLOAT32_MAX
        or (factor == 1 and value == 0)
        or not img.is_contiguous()
        or (out is not None and not out.is_contiguous())
    ):
        return None
    flat = img.numpy().reshape(-1)
    if out is not None:
        _scale_numkong(flat, float(factor), float(value), out=out.numpy().reshape(-1))
        return out
    return numpy_to_tensor_storage(_scale_numkong(flat, float(factor), float(value))).reshape(img.shape)


def _multiply_add_scalar_tensor(
    img: torch.Tensor,
    factor: float,
    value: float,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Avoid channel packing for axis-independent scalars; keep the selected NumPy kernel."""
    image = img.numpy().reshape(1, -1, 1)
    destination = None if out is None else image if out is img else out.numpy().reshape(image.shape)
    result = multiply_add(image, factor, value, out=destination)
    if out is not None:
        return out
    return img if result is image else numpy_to_tensor_storage(result).reshape(img.shape)


def _multiply_add_batch(
    img: torch.Tensor,
    factor: float | np.ndarray,
    value: float | np.ndarray,
    layout: TensorLayout,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    whole_storage = _multiply_add_scalar_batch_storage(img, factor, value, out=out)
    if whole_storage is not None:
        return whole_storage
    return _multiply_add_tensor_batch(img, factor, value, layout, out=out)


def _multiply_add_tensor(
    img: torch.Tensor,
    factor: ValueType | torch.Tensor,
    value: ValueType | torch.Tensor,
    layout: TensorLayout,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    if img.dtype == torch.float16:
        half_factor = _torch_half_control(factor, img, layout)
        half_value = _torch_half_control(value, img, layout)
        if half_factor is not None and half_value is not None:
            product = torch.mul(img, half_factor)
            can_add_inplace = out is None and (
                not isinstance(half_value, torch.Tensor)
                or torch.broadcast_shapes(product.shape, half_value.shape) == product.shape
            )
            return product.add_(half_value) if can_add_inplace else torch.add(product, half_value, out=out)
    factor_value = tensor_operand_to_numpy(factor, layout)
    bias_value = tensor_operand_to_numpy(value, layout)
    if img.dtype == torch.uint8:
        channels = get_num_channels(img, layout=layout)
        factor_ok = np.ndim(factor_value) == 0 or (
            isinstance(factor_value, np.ndarray) and factor_value.shape == (channels,)
        )
        bias_ok = np.ndim(bias_value) == 0 or (isinstance(bias_value, np.ndarray) and bias_value.shape == (channels,))
        if factor_ok and bias_ok:
            factor_converted = convert_value(factor_value, channels)
            bias_converted = convert_value(bias_value, channels)
            is_scalar_lut = np.ndim(factor_converted) == 0 and np.ndim(bias_converted) == 0
            table = (
                _multiply_add_uint8_scalar_table(float(factor_converted), float(bias_converted))
                if is_scalar_lut
                else _multiply_add_uint8_vector_table(factor_converted, bias_converted)
            )
            return (
                _tensor_shared_uint8_lut(img, table, out=out)
                if is_scalar_lut
                else _apply_uint8_lut(img, table, out=out, layout=layout)
            )
    if layout in ("NCHW", "NCDHW") and img.shape[0]:
        return _multiply_add_batch(img, factor_value, bias_value, layout, out=out)
    if (
        img.dtype == torch.float32
        and isinstance(factor_value, (float, int))
        and isinstance(bias_value, (float, int))
        and img.is_contiguous()
        and (out is None or out.is_contiguous())
    ):
        return _multiply_add_scalar_tensor(img, factor_value, bias_value, out=out)
    image_view = tensor_to_numpy_channel_last(img, layout)
    destination = None if out is None else image_view if out is img else tensor_to_numpy_channel_last(out, layout)
    result = multiply_add(image_view, factor_value, bias_value, out=destination)
    if out is not None:
        return out
    return img if result is image_view else numpy_to_tensor_layout(result, layout)


@overload
def multiply_add(
    img: NDArray[np.uint8],
    factor: ValueType,
    value: ValueType,
    *,
    out: NDArray[np.uint8] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.uint8]: ...


@overload
def multiply_add(
    img: NDArray[np.float16],
    factor: ValueType,
    value: ValueType,
    *,
    out: NDArray[np.float16] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.float16]: ...


@overload
def multiply_add(
    img: NDArray[np.float32],
    factor: ValueType,
    value: ValueType,
    *,
    out: NDArray[np.float32] | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.float32]: ...


@overload
def multiply_add(
    img: torch.Tensor,
    factor: ValueType | torch.Tensor,
    value: ValueType | torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    layout: TensorLayout,
) -> torch.Tensor: ...


def multiply_add(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor,
    factor: ValueType | torch.Tensor,
    value: ValueType | torch.Tensor,
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor | None = None,
    layout: TensorLayout | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor:
    """Compute ``img * factor + value`` with the existing fused or two-rounding route.

    Uint8 scalar/channel controls saturate and truncate one float32 table.
    Floating images also accept broadcastable fields and preserve their raw range.
    Half Torch/NumPy kernels round the product before addition; the selected
    NumKong scalar kernel retains its fused rounding. Float32 scalar controls always use that kernel, so results
    can differ from two roundings by up to one ULP, and an intermediate that would overflow float32 does not
    produce inf when the fused result is finite.

    Without ``out``, inputs stay unchanged and identity results are allowed.
    A supplied output matches the image dtype, shape, container and layout and is
    returned by identity. Writable strides and exact image/full-field aliases are
    supported; other overlapping views and broadcast controls sharing output are
    outside the caller-validated contract. Some routes keep an intermediate buffer.
    NumPy is channel-last; Tensor calls require an explicit layout.
    """
    if isinstance(img, torch.Tensor):
        return _multiply_add_tensor(
            img,
            factor,
            value,
            cast("TensorLayout", layout),
            out=cast("torch.Tensor | None", out),
        )
    destination = cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None", out)
    if img.size == 0:
        return img if destination is None else destination
    channels = get_num_channels(img)
    factor = convert_value(factor, channels)
    value = convert_value(value, channels)
    if _is_uint8_image(img):
        return _multiply_add_lut(img, factor, value, out=cast("NDArray[np.uint8] | None", destination))
    if _is_float16_image(img):
        return _multiply_add_half(img, factor, value, out=cast("NDArray[np.float16] | None", destination))
    image = cast("NDArray[np.float32]", img)
    if isinstance(factor, (float, int)) and isinstance(value, (float, int)) and factor == 1 and value == 0:
        return (
            image
            if destination is None or destination is image
            else _cast_float_numpy(image, np.float32, out=cast("NDArray[np.float32]", destination))
        )
    if (
        isinstance(factor, (float, int))
        and isinstance(value, (float, int))
        and -_FLOAT32_MAX <= factor <= _FLOAT32_MAX
        and -_FLOAT32_MAX <= value <= _FLOAT32_MAX
    ):
        result = _scale_numkong(
            image,
            float(factor),
            float(value),
            out=cast("NDArray[np.float32] | None", destination),
        )
    else:
        rows_result = (
            _multiply_add_float32_rows(image, factor, value, cast("NDArray[np.float32] | None", destination))
            if image.shape[-1] != 1
            else None
        )
        result = _multiply_add_numpy(image, factor, value) if rows_result is None else rows_result
    if destination is not None and result is not destination:
        np.copyto(destination, result)
    return result if destination is None else destination
