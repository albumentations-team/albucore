from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from albucore import c_order_copy
from albucore.tensor_bridge import TensorLayout, numpy_to_tensor_layout, numpy_to_tensor_storage

_IMAGE_VIEWS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "hflip": lambda x: x[:, ::-1],
    "vflip": lambda x: x[::-1],
    "rot180": lambda x: x[::-1, ::-1],
    "transpose": lambda x: x.swapaxes(0, 1),
    "rot90": np.rot90,
    "rot270": lambda x: np.rot90(x, 3),
    "anti_transpose": lambda x: np.rot90(x, 2).swapaxes(0, 1),
    "crop": lambda x: x[1:-1, 1:-1],
    "cropped_hflip": lambda x: x[1:-1, -2:0:-1],
    "cropped_rot180": lambda x: x[-2:0:-1, -2:0:-1],
    "cropped_transpose": lambda x: x[1:-1, 1:-1].swapaxes(0, 1),
    "channel_reversed": lambda x: x[:, ::-1, ::-1],
    "strided_hflip": lambda x: x[:, ::-2],
}
_BATCH_VIEWS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "hflip": lambda x: x[..., ::-1, :],
    "vflip": lambda x: x[..., ::-1, :, :],
    "rot180": lambda x: np.rot90(x, 2, axes=(-3, -2)),
    "transpose": lambda x: x.swapaxes(-3, -2),
    "rot90": lambda x: np.rot90(x, 1, axes=(-3, -2)),
    "cropped_hflip": lambda x: x[..., 1:-1, -2:0:-1, :],
    "cropped_transpose": lambda x: x[..., 1:-1, 1:-1, :].swapaxes(-3, -2),
    "every_other_hflip": lambda x: x[::2, ..., ::-1, :],
}
_DTYPES = [np.bool_, np.uint8, np.int8, np.uint16, np.int16, np.int32, np.int64, np.float16, np.float32, np.float64]
# The small shape stays under the kernel size thresholds; the large ones exceed them for every channel count.
_PLANES = [(9, 13), (83, 97)]
_AXES: dict[TensorLayout, tuple[int, ...]] = {
    "CHW": (2, 0, 1),
    "NCHW": (0, 3, 1, 2),
    "CDHW": (3, 0, 1, 2),
    "NCDHW": (0, 4, 1, 2, 3),
}
_LEADING: dict[TensorLayout, tuple[int, ...]] = {"CHW": (), "NCHW": (2,), "CDHW": (3,), "NCDHW": (2, 3)}


def _random_array(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    return np.random.default_rng(137).integers(0, 100, shape).astype(dtype)


def _assert_c_order_copy(view: np.ndarray) -> None:
    result = c_order_copy(view)

    assert result.flags.c_contiguous
    assert result.flags.writeable
    assert result.dtype == view.dtype
    assert result.shape == view.shape
    assert not np.shares_memory(result, view)
    np.testing.assert_array_equal(result, view)


@pytest.mark.parametrize("view", _IMAGE_VIEWS)
@pytest.mark.parametrize("plane", _PLANES)
@pytest.mark.parametrize("channels", [None, 1, 3, 4, 5, 9, 17, 40])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_c_order_copy_of_image_views(view: str, plane: tuple[int, int], channels: int | None, dtype: Any) -> None:
    if view == "channel_reversed" and channels is None:
        pytest.skip("a 2D array has no channel axis")
    array = _IMAGE_VIEWS[view](_random_array(plane if channels is None else (*plane, channels), dtype))
    if array.flags.c_contiguous:
        pytest.skip("the view of this shape needs no copy")

    _assert_c_order_copy(array)


@pytest.mark.parametrize("view", _BATCH_VIEWS)
@pytest.mark.parametrize("shape", [(3, 9, 13, 1), (3, 83, 97, 1), (3, 83, 97, 3), (3, 83, 97, 5), (2, 3, 83, 97, 3)])
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_c_order_copy_of_batch_views(view: str, shape: tuple[int, ...], dtype: Any) -> None:
    _assert_c_order_copy(_BATCH_VIEWS[view](_random_array(shape, dtype)))


@pytest.mark.parametrize("dtype", [np.dtype(">f4"), np.dtype("U3")])
def test_c_order_copy_keeps_dtypes_without_a_kernel(dtype: np.dtype) -> None:
    _assert_c_order_copy(_random_array((83, 97, 3), np.int64).astype(dtype)[:, ::-1])


def test_c_order_copy_of_read_only_view() -> None:
    array = _random_array((83, 97, 3), np.uint8)
    array.flags.writeable = False

    _assert_c_order_copy(array[:, ::-1])


def test_c_order_copy_returns_contiguous_input() -> None:
    array = _random_array((83, 97, 3), np.uint8)

    assert c_order_copy(array) is array


@pytest.mark.parametrize("shape", [(40_000, 1, 3), (1, 40_000, 3)])
def test_c_order_copy_returns_mirrored_length_one_axis_as_is(shape: tuple[int, ...]) -> None:
    array = np.zeros(shape, dtype=np.uint8)
    view = array[:, ::-1] if shape[1] == 1 else array[::-1]

    assert view.flags.c_contiguous
    assert c_order_copy(view) is view


@pytest.mark.parametrize(("view", "kernel"), [("hflip", "flip"), ("cropped_rot180", "flip"), ("rot90", "transpose")])
def test_c_order_copy_uses_the_block_kernel(monkeypatch: pytest.MonkeyPatch, view: str, kernel: str) -> None:
    calls = []
    original = getattr(cv2, kernel)

    def spy(*args: Any, **kwargs: Any) -> np.ndarray:
        calls.append(args[0].shape)
        return original(*args, **kwargs)

    array = _IMAGE_VIEWS[view](_random_array((83, 97, 3), np.uint8))
    monkeypatch.setattr(cv2, kernel, spy)

    _assert_c_order_copy(array)

    assert calls


@pytest.mark.parametrize("view", ["hflip", "rot180", "transpose", "rot90", "cropped_hflip", "cropped_transpose"])
@pytest.mark.parametrize("layout", _AXES)
@pytest.mark.parametrize("channels", [1, 3, 4, 5])
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_tensor_bridge_of_mirrored_and_transposed_views(
    view: str, layout: TensorLayout, channels: int, dtype: Any
) -> None:
    leading = _LEADING[layout]
    base = _random_array((*leading, 131, 137, channels), dtype)
    views = _BATCH_VIEWS if leading else _IMAGE_VIEWS
    array = views.get(view, _BATCH_VIEWS[view])(base)

    result = numpy_to_tensor_layout(array, layout, contiguous=True)
    storage = numpy_to_tensor_storage(array, contiguous=True)

    assert result.is_contiguous()
    assert storage.is_contiguous()
    np.testing.assert_array_equal(result.numpy(), array.transpose(_AXES[layout]))
    np.testing.assert_array_equal(storage.numpy(), array)
    assert result.dtype == storage.dtype == torch.from_numpy(base).dtype
