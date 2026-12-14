"""Measured FP16/FP32 storage casts without intensity scaling."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar, cast

import numkong as nk
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


_FloatType = TypeVar("_FloatType", bound=np.float16 | np.float32)
_NUMKONG_X86_CAST = bool(nk.get_capabilities().get("skylake"))
_NUMKONG_CAST_MIN_ELEMENTS = 16_384
_FLOAT_DTYPES = (np.dtype(np.float16), np.dtype(np.float32))


def _half_is_finite(image: np.ndarray) -> bool:
    unsigned_max = int(image.view(np.uint16).max())
    if unsigned_max & 0x7C00 == 0x7C00:
        return False
    return unsigned_max < 0x8000 or int(image.view(np.int16).max()) & 0x7C00 != 0x7C00


def _numkong_cast_preserves_numpy_errors(image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]) -> bool:
    if image.dtype == np.float16:
        return _half_is_finite(image)
    # NumKong does not report NumPy's narrowing overflow, underflow, or invalid errors.
    return np.geterr()["under"] == "ignore" and bool(image.min() > -65_520 and image.max() < 65_520)


def _cast_float_numpy(
    image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    dtype: type[_FloatType] | np.dtype[_FloatType],
    *,
    out: NDArray[_FloatType] | None = None,
    vector_field: bool = False,
) -> NDArray[_FloatType]:
    """Cast between float16 and float32 storage, using NumKong in the measured native contiguous x86 region.

    Images, masks and volumes are finite, so the NumKong route runs without a scan: it does not raise NumPy's
    narrowing overflow, underflow or invalid warnings. ``vector_field=True`` is for ``remap`` fields, where NaN marks
    an invalid vector and must keep NumPy's exact cast: a full-array finiteness scan routes non-finite data to NumPy.
    """
    if (
        _NUMKONG_X86_CAST
        and image.size >= _NUMKONG_CAST_MIN_ELEMENTS
        and image.flags.c_contiguous
        and (out is None or out.flags.c_contiguous)
        and image.dtype != dtype
        and image.dtype in _FLOAT_DTYPES
        and dtype in _FLOAT_DTYPES
        and (not vector_field or _numkong_cast_preserves_numpy_errors(image))
    ):
        result = np.empty(image.shape, dtype=dtype) if out is None else out
        nk.astype(image, "float32" if dtype == np.float32 else "float16", out=result)
        return cast("NDArray[_FloatType]", result)
    if out is not None:
        np.copyto(out, image, casting="unsafe")
        return out
    return cast("NDArray[_FloatType]", image.astype(dtype, copy=False))
