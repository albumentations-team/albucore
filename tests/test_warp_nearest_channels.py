"""Nearest warps pick the same source pixels for every channel count and dtype."""

from collections.abc import Callable

import cv2
import numpy as np
import pytest
import torch

from albucore.geometric import copy_make_border, remap, warp_affine, warp_perspective

_HEIGHT, _WIDTH = 67, 83
_DSIZE = (71, 59)
_CHANNELS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 129, 130)
_DTYPES = (np.uint8, np.float16, np.float32)
_BORDERS = (
    cv2.BORDER_CONSTANT,
    cv2.BORDER_REPLICATE,
    cv2.BORDER_REFLECT,
    cv2.BORDER_REFLECT_101,
    cv2.BORDER_WRAP,
    cv2.BORDER_TRANSPARENT,
)
_AFFINE = {
    "half_pixel": [[1, 0, -2.5], [0, 1, 1.5], [0, 0, 1]],
    "rotation": [[0.93, -0.41, 17.3], [0.37, 0.88, -9.7], [0, 0, 1]],
    "projective": [[0.93, -0.41, 17.3], [0.37, 0.88, -9.7], [1.1e-3, -7e-4, 1]],
}
_CASES = [
    pytest.param(warp_affine, "half_pixel", id="affine-half-pixel"),
    pytest.param(warp_affine, "rotation", id="affine-rotation"),
    pytest.param(warp_perspective, "half_pixel", id="perspective-half-pixel"),
    pytest.param(warp_perspective, "projective", id="perspective-projective"),
]


def _matrix(name: str) -> np.ndarray:
    return np.array(_AFFINE[name], dtype=np.float32)


def _image(dtype: type[np.generic], channels: int) -> np.ndarray:
    values = np.random.default_rng(1).integers(0, 256, (_HEIGHT, _WIDTH, channels), np.uint8)
    return values if dtype == np.uint8 else (values / 255).astype(dtype)


def _warp_each_channel(
    warp: Callable[..., np.ndarray],
    image: np.ndarray,
    matrix: np.ndarray,
    border_mode: int,
    values: np.ndarray,
) -> np.ndarray:
    planes = []
    for channel, value in enumerate(values):
        destination = np.full((_DSIZE[1], _DSIZE[0], 1), 3, dtype=image.dtype)
        warp(
            image[..., channel : channel + 1].copy(),
            matrix,
            _DSIZE,
            cv2.INTER_NEAREST,
            border_mode,
            float(value),
            destination,
        )
        planes.append(destination)
    return np.concatenate(planes, axis=-1)


@pytest.mark.parametrize("border_mode", _BORDERS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("channels", _CHANNELS)
@pytest.mark.parametrize(("warp", "matrix_name"), _CASES)
def test_nearest_warp_matches_each_channel_alone(
    warp: Callable[..., np.ndarray],
    matrix_name: str,
    channels: int,
    dtype: type[np.generic],
    border_mode: int,
) -> None:
    image = _image(dtype, channels)
    matrix = _matrix(matrix_name)
    destination = np.full((_DSIZE[1], _DSIZE[0], channels), 3, dtype=dtype)
    expected = _warp_each_channel(warp, image, matrix, border_mode, np.zeros(channels))

    result = warp(image, matrix, _DSIZE, cv2.INTER_NEAREST, border_mode, dst=destination)

    assert result is destination
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("channels", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("warp", [warp_affine, warp_perspective])
def test_nearest_warp_tie_rounding(
    warp: Callable[..., np.ndarray],
    channels: int,
    dtype: type[np.generic],
) -> None:
    image = np.dstack([np.tile(np.arange(16, dtype=dtype), (4, 1))] * channels)
    matrix = np.array([[1, 0, -0.5], [0, 1, 0], [0, 0, 1]], dtype=np.float32)

    result = warp(image, matrix, (8, 4), cv2.INTER_NEAREST)

    # Half to even, except that IPP affine warps round up.
    ipp_affine = warp is warp_affine and cv2.ipp.useIPP()
    expected = [1, 2, 3, 4, 5, 6, 7, 8] if ipp_affine else [0, 2, 2, 4, 4, 6, 6, 8]
    np.testing.assert_array_equal(result[0], np.repeat(np.array(expected)[:, None], channels, axis=1))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("channels", [2, 3, 5, 8, 9, 130])
@pytest.mark.parametrize(
    "border_value",
    [7, np.float32(9), 300, 2.5, (11, 22), (1, 2, 3, 4), "per_channel"],
    ids=["int", "numpy-scalar", "out-of-range", "fraction", "pair", "four", "per-channel"],
)
@pytest.mark.parametrize("warp", [warp_affine, warp_perspective])
def test_nearest_warp_border_value(
    warp: Callable[..., np.ndarray],
    border_value: object,
    channels: int,
    dtype: type[np.generic],
) -> None:
    if isinstance(border_value, str):
        border_value = np.arange(channels) + 1
    # OpenCV pads a short value to four with zeros and repeats those four.
    if np.isscalar(border_value):
        values = np.full(channels, border_value, dtype=np.float64)
    elif len(border_value) <= 4:
        values = np.resize((*border_value, 0, 0)[:4], channels)
    else:
        values = border_value
    image = _image(dtype, channels)
    matrix = _matrix("rotation")

    result = warp(image, matrix, _DSIZE, cv2.INTER_NEAREST, border_value=border_value)

    np.testing.assert_array_equal(result, _warp_each_channel(warp, image, matrix, cv2.BORDER_CONSTANT, values))


@pytest.mark.parametrize("border_mode", [cv2.BORDER_REFLECT, cv2.BORDER_REFLECT_101, cv2.BORDER_WRAP])
@pytest.mark.parametrize("channels", [2, 5, 9, 130])
@pytest.mark.parametrize("warp", [warp_affine, warp_perspective])
def test_nearest_warp_far_outside_the_source(
    warp: Callable[..., np.ndarray],
    channels: int,
    border_mode: int,
) -> None:
    image = _image(np.uint8, channels)
    matrix = np.array([[0.001, 0, 40], [0, 1, 0], [0, 0, 1]], dtype=np.float32)

    result = warp(image, matrix, _DSIZE, cv2.INTER_NEAREST, border_mode)

    np.testing.assert_array_equal(result, _warp_each_channel(warp, image, matrix, border_mode, np.zeros(channels)))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("channels", [1, 2, 5, 9])
@pytest.mark.parametrize("warp", [warp_affine, warp_perspective])
def test_nearest_warp_strided_and_aliased_arrays(
    warp: Callable[..., np.ndarray],
    channels: int,
    dtype: type[np.generic],
) -> None:
    image = _image(dtype, channels)
    matrix = _matrix("rotation")
    size = (_WIDTH, _HEIGHT)
    expected = warp(image, matrix, size, cv2.INTER_NEAREST)

    strided = np.dstack([image, image])[..., :channels]
    padded = np.zeros((_HEIGHT, _WIDTH, channels * 2), dtype=dtype)
    destination = padded[..., ::2]
    result = warp(strided, matrix, size, cv2.INTER_NEAREST, dst=destination)

    assert result is destination
    np.testing.assert_array_equal(destination, expected)
    assert not padded[..., 1::2].any()

    aliased = image.copy()
    assert warp(aliased, matrix, size, cv2.INTER_NEAREST, dst=aliased) is aliased
    np.testing.assert_array_equal(aliased, expected)


@pytest.mark.parametrize("layout", ["CHW", "NCHW"])
@pytest.mark.parametrize("channels", [1, 2, 5, 9])
@pytest.mark.parametrize("warp", [warp_affine, warp_perspective])
def test_tensor_nearest_warp_matches_numpy(
    warp: Callable[..., np.ndarray],
    channels: int,
    layout: str,
) -> None:
    image = _image(np.uint8, channels)
    matrix = _matrix("half_pixel")
    expected = torch.from_numpy(warp(image, matrix, _DSIZE, cv2.INTER_NEAREST)).permute(2, 0, 1)
    tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()
    if layout == "NCHW":
        tensor, expected = tensor[None], expected[None]

    result = warp(tensor, matrix, _DSIZE, cv2.INTER_NEAREST, layout=layout)

    assert torch.equal(result, expected)


@pytest.mark.parametrize("border_value", [None, tuple(range(130))], ids=["default", "per-channel"])
@pytest.mark.parametrize("operation", ["warp_affine", "warp_perspective", "remap"])
def test_linear_transparent_border_keeps_destination_above_opencv_channel_limit(
    operation: str,
    border_value: tuple[int, ...] | None,
) -> None:
    image = _image(np.uint8, 130)
    if operation == "remap":
        map_x = np.full((_DSIZE[1], _DSIZE[0]), -10, dtype=np.float32)
        arguments = (map_x, map_x, cv2.INTER_LINEAR)
        warp = remap
    else:
        arguments = (np.array([[1, 0, 500], [0, 1, 0], [0, 0, 1]], dtype=np.float32), _DSIZE, cv2.INTER_LINEAR)
        warp = warp_affine if operation == "warp_affine" else warp_perspective
    destination = np.full((_DSIZE[1], _DSIZE[0], 130), 3, dtype=np.uint8)

    warp(image, *arguments, cv2.BORDER_TRANSPARENT, border_value, destination)

    np.testing.assert_array_equal(destination, 3)


@pytest.mark.parametrize("matrix_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", [3, 5, 9])
@pytest.mark.parametrize("warp", [warp_affine, warp_perspective])
def test_float16_nearest_warp_matches_float32_with_strided_columns(
    warp: Callable[..., np.ndarray],
    channels: int,
    matrix_dtype: type[np.generic],
) -> None:
    image = _image(np.float16, channels)[:, ::2]
    matrix = _matrix("rotation").astype(matrix_dtype)

    result = warp(image, matrix, _DSIZE, cv2.INTER_NEAREST, border_value=0.25)

    expected = warp(image.astype(np.float32), matrix, _DSIZE, cv2.INTER_NEAREST, border_value=0.25)
    np.testing.assert_array_equal(result, expected.astype(np.float16))


@pytest.mark.parametrize("channels", [1, 3])
def test_remap_with_one_array_for_both_maps(channels: int) -> None:
    image = _image(np.uint8, channels)
    shared = np.tile(np.arange(60, dtype=np.float32), (40, 1))

    result = remap(image, shared, shared, cv2.INTER_NEAREST, cv2.BORDER_REFLECT)

    np.testing.assert_array_equal(result, remap(image, shared, shared.copy(), cv2.INTER_NEAREST, cv2.BORDER_REFLECT))


@pytest.mark.parametrize("channels", [1, 2, 3, 5, 9])
@pytest.mark.parametrize(("warp", "matrix_name"), _CASES)
def test_nearest_warp_picks_the_same_pixels_for_every_dtype(
    warp: Callable[..., np.ndarray],
    matrix_name: str,
    channels: int,
) -> None:
    image = _image(np.uint8, channels)
    matrix = _matrix(matrix_name)
    expected = warp(image, matrix, _DSIZE, cv2.INTER_NEAREST)

    for dtype in (np.float16, np.float32):
        result = warp(image.astype(dtype), matrix, _DSIZE, cv2.INTER_NEAREST)

        np.testing.assert_array_equal(result, expected.astype(dtype))


@pytest.mark.parametrize("shape", [(1, 9), (9, 1), (2, 2)])
@pytest.mark.parametrize("channels", [2, 5, 9])
@pytest.mark.parametrize("warp", [warp_affine, warp_perspective])
def test_nearest_warp_of_tiny_images(
    warp: Callable[..., np.ndarray],
    channels: int,
    shape: tuple[int, int],
) -> None:
    image = _image(np.uint8, channels)[: shape[0], : shape[1]]
    matrix = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]], dtype=np.float32)

    result = warp(image, matrix, _DSIZE, cv2.INTER_NEAREST, cv2.BORDER_REPLICATE)

    expected = _warp_each_channel(warp, image, matrix, cv2.BORDER_REPLICATE, np.zeros(channels))
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize("warp", [warp_affine, warp_perspective])
def test_nearest_warp_into_column_strided_destination(
    warp: Callable[..., np.ndarray],
    channels: int,
    dtype: type[np.generic],
) -> None:
    image = _image(dtype, channels)
    matrix = _matrix("rotation")
    padded = np.full((_DSIZE[1], _DSIZE[0] * 2, channels), 3, dtype=dtype)
    destination = padded[:, ::2]
    expected = np.full_like(destination, 3)
    warp(image, matrix, _DSIZE, cv2.INTER_NEAREST, cv2.BORDER_TRANSPARENT, dst=expected)

    result = warp(image, matrix, _DSIZE, cv2.INTER_NEAREST, cv2.BORDER_TRANSPARENT, dst=destination)

    assert result is destination
    np.testing.assert_array_equal(destination, expected)
    np.testing.assert_array_equal(padded[:, 1::2], 3)


@pytest.mark.parametrize("dsize", [(32_770, 2), (2, 32_770)], ids=["wide", "tall"])
@pytest.mark.parametrize("channels", [5, 9])
@pytest.mark.parametrize("warp", [warp_affine, warp_perspective])
def test_nearest_warp_output_beyond_the_remap_side_limit(
    warp: Callable[..., np.ndarray],
    channels: int,
    dsize: tuple[int, int],
) -> None:
    image = _image(np.uint8, channels)
    matrix = np.eye(3, dtype=np.float32)

    result = warp(image, matrix, dsize, cv2.INTER_NEAREST, cv2.BORDER_WRAP)

    height, width = np.arange(dsize[1]) % _HEIGHT, np.arange(dsize[0]) % _WIDTH
    np.testing.assert_array_equal(result, image[height[:, None], width])


@pytest.mark.parametrize("border_value", [np.float32(7), np.uint8(7)])
@pytest.mark.parametrize("operation", ["warp_affine", "warp_perspective", "remap", "copy_make_border"])
def test_numpy_scalar_border_value(operation: str, border_value: np.generic) -> None:
    image = _image(np.uint8, 3)
    matrix = np.array([[1, 0, 500], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    if operation == "copy_make_border":
        result = copy_make_border(image, 0, 0, 4, 0, value=border_value)[:, :4]
    elif operation == "remap":
        outside = np.full((_DSIZE[1], _DSIZE[0]), -10, dtype=np.float32)
        result = remap(image, outside, outside, border_value=border_value)
    else:
        warp = warp_affine if operation == "warp_affine" else warp_perspective
        result = warp(image, matrix, _DSIZE, border_value=border_value)

    np.testing.assert_array_equal(result, 7)


def test_tiled_nearest_warp_reads_a_source_inside_its_destination() -> None:
    storage = np.zeros((2, 32_770, 5), dtype=np.uint8)
    source = storage[:, :_WIDTH]
    source[:] = np.arange(_WIDTH, dtype=np.uint8)[:, None]
    matrix = np.array([[1, 0, -1], [0, 1, 0]], dtype=np.float32)

    warp_affine(source, matrix, (32_770, 2), cv2.INTER_NEAREST, cv2.BORDER_WRAP, dst=storage)

    expected = ((np.arange(32_770) + 1) % _WIDTH).astype(np.uint8)
    np.testing.assert_array_equal(storage, np.broadcast_to(expected[:, None], storage.shape))
