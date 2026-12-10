"""Images with more channels than OpenCV supports give the same results as per-channel processing."""

from collections.abc import Callable

import cv2
import numpy as np
import pytest
import torch

import albucore
from albucore.utils import get_opencv_max_channels

# Four-channel chunking leaves a one-channel or a two-channel tail.
_CHANNELS = (get_opencv_max_channels() + 1, get_opencv_max_channels() + 2)
_DTYPES = (np.uint8, np.float16, np.float32)
_SPATIAL = (12, 14)
_MAP_X, _MAP_Y = np.meshgrid(np.arange(14, dtype=np.float32) + 0.25, np.arange(12, dtype=np.float32) + 0.25)
_KERNEL = np.random.default_rng(1).random((3, 3)).astype(np.float32) / 4
_SEPARABLE_KERNEL = np.outer(cv2.getGaussianKernel(9, 2), cv2.getGaussianKernel(9, 2)).astype(np.float32)

Operation = Callable[[np.ndarray, np.ndarray, slice], np.ndarray]

_SPATIAL_OPERATIONS: dict[str, Operation] = {
    "box_blur": lambda img, _, __: albucore.box_blur(img, 3),
    "median_blur_3": lambda img, _, __: albucore.median_blur(img, 3),
    "median_blur_7": lambda img, _, __: albucore.median_blur(img, 7),
    "convolve": lambda img, _, __: albucore.convolve(img, _KERNEL),
    "convolve_separable": lambda img, _, __: albucore.convolve(img, _SEPARABLE_KERNEL),
    "unsharp_mask": lambda img, _, __: albucore.unsharp_mask(img, 3, 1.0, 0.5, 10),
    "erode": lambda img, _, __: albucore.erode(img, np.ones((3, 3), np.uint8)),
    "dilate": lambda img, _, __: albucore.dilate(img, np.ones((3, 3), np.uint8)),
    "resize_nearest": lambda img, _, __: albucore.resize(img, (7, 6), interpolation=cv2.INTER_NEAREST),
    "resize_linear": lambda img, _, __: albucore.resize(img, (21, 18)),
    "resize_area": lambda img, _, __: albucore.resize(img, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
    "remap": lambda img, _, __: albucore.remap(img, _MAP_X, _MAP_Y),
    "pad_reflect": lambda img, _, __: albucore.copy_make_border(img, 1, 2, 3, 4, cv2.BORDER_REFLECT_101),
    "pad_constant": lambda img, _, __: albucore.copy_make_border(img, 1, 2, 3, 4, cv2.BORDER_CONSTANT, 1),
}

_POINTWISE_OPERATIONS: dict[str, Operation] = {
    "add_field": lambda img, other, _: albucore.add(img, other),
    "add_signed_field": lambda img, other, _: albucore.add(img, other.astype(np.float32) - 0.5),
    "multiply_field": lambda img, other, _: albucore.multiply(img, other),
    "multiply_float_field": lambda img, other, _: albucore.multiply(img, other.astype(np.float32) * 0.01),
    "multiply_vector": lambda img, _, channels: albucore.multiply(img, np.linspace(0.5, 1.5, 200)[channels]),
    "add_weighted": lambda img, other, _: albucore.add_weighted(img, 0.5, other, 0.4),
    "power": lambda img, _, __: albucore.power(img, 1.3),
    "normalize": lambda img, _, __: albucore.normalize(img, 0.4, 2.0),
    "normalize_per_channel": lambda img, _, __: albucore.normalize_per_image(img, "image_per_channel"),
    "convert_to_float32": lambda img, _, __: albucore.convert_dtype(img, np.float32),
}


def _images(dtype: type[np.generic], channels: int, spatial: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    values = np.random.default_rng(0).integers(0, 256, (2, *spatial, channels), np.uint8)
    if dtype != np.uint8:
        values = (values / 255).astype(dtype)
    return values[0], values[1]


def _assert_matches_per_channel(
    operation: Operation,
    img: np.ndarray,
    other: np.ndarray,
) -> None:
    expected = np.concatenate(
        [
            operation(
                np.ascontiguousarray(img[..., channel : channel + 1]),
                np.ascontiguousarray(other[..., channel : channel + 1]),
                slice(channel, channel + 1),
            )
            for channel in range(img.shape[-1])
        ],
        axis=-1,
    )

    result = operation(img, other, slice(img.shape[-1]))

    assert result.dtype == expected.dtype
    assert result.shape == expected.shape
    # Backends differ by rounding only: one uint8 level, or one float16 step near one.
    tolerance = 1 if result.dtype == np.uint8 else 2e-3 if result.dtype == np.float16 else 1e-5
    np.testing.assert_allclose(result.astype(np.float64), expected.astype(np.float64), rtol=0, atol=tolerance)


@pytest.mark.parametrize("channels", _CHANNELS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("name", _SPATIAL_OPERATIONS)
def test_spatial_operations_above_opencv_channel_limit(name: str, dtype: type[np.generic], channels: int) -> None:
    _assert_matches_per_channel(_SPATIAL_OPERATIONS[name], *_images(dtype, channels, _SPATIAL))


@pytest.mark.parametrize("spatial", [_SPATIAL, (1, 14)])
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("name", _POINTWISE_OPERATIONS)
def test_pointwise_operations_above_opencv_channel_limit(
    name: str,
    dtype: type[np.generic],
    spatial: tuple[int, int],
) -> None:
    _assert_matches_per_channel(_POINTWISE_OPERATIONS[name], *_images(dtype, _CHANNELS[0], spatial))


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("operation", [albucore.exp, albucore.sqrt])
def test_elementwise_above_opencv_channel_limit(
    operation: Callable[[np.ndarray], np.ndarray],
    dtype: type[np.generic],
) -> None:
    img = _images(dtype, _CHANNELS[0], _SPATIAL)[0]

    _assert_matches_per_channel(lambda array, _, __: operation(array), img, img)


def test_match_histograms_above_opencv_channel_limit() -> None:
    img, reference = _images(np.uint8, _CHANNELS[0], _SPATIAL)

    _assert_matches_per_channel(
        lambda array, other, _: albucore.match_histograms_uint8(array, other),
        img,
        reference,
    )


@pytest.mark.parametrize("spatial", [(4, 0), (0, 4)])
def test_lookup_tables_accept_empty_images_above_opencv_channel_limit(spatial: tuple[int, int]) -> None:
    img = np.zeros((*spatial, _CHANNELS[0]), np.uint8)

    assert albucore.convert_dtype(img, np.float32).shape == img.shape
    assert albucore.multiply(img, np.full(_CHANNELS[0], 1.5, np.float32)).shape == img.shape


def test_copy_make_border_writes_dst_above_opencv_channel_limit() -> None:
    img = _images(np.uint8, _CHANNELS[0], _SPATIAL)[0]
    destination = np.empty((_SPATIAL[0] + 3, _SPATIAL[1] + 7, _CHANNELS[0]), np.uint8)

    result = albucore.copy_make_border(img, 1, 2, 3, 4, cv2.BORDER_REFLECT_101, dst=destination)

    assert result is destination
    np.testing.assert_array_equal(destination, np.pad(img, ((1, 2), (3, 4), (0, 0)), mode="reflect"))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_global_min_max_above_opencv_channel_limit(dtype: type[np.generic]) -> None:
    img = _images(dtype, _CHANNELS[0], _SPATIAL)[0]
    expected = albucore.normalize_per_image(img.reshape(_SPATIAL[0], -1, 1), "min_max").reshape(img.shape)

    np.testing.assert_array_equal(albucore.normalize_per_image(img, "min_max"), expected)


@pytest.mark.parametrize("ksize", [3, 7])
def test_median_blur_channel_last_tensor_above_opencv_channel_limit(ksize: int) -> None:
    img = _images(np.uint8, _CHANNELS[0], _SPATIAL)[0]
    tensor = torch.from_numpy(img).permute(2, 0, 1)

    result = albucore.median_blur(tensor, ksize, layout="CHW")

    np.testing.assert_array_equal(result.permute(1, 2, 0).numpy(), albucore.median_blur(img, ksize))


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint16, np.int16, np.int32])
def test_copy_make_border_rounds_and_saturates_integer_fills_like_opencv(dtype: type) -> None:
    values = (2.7, 70000, 16777217, -5, 0)
    expected = [
        cv2.copyMakeBorder(np.zeros((1, 1), dtype), 1, 0, 0, 0, cv2.BORDER_CONSTANT, value=value)[0, 0]
        for value in values
    ]

    result = albucore.copy_make_border(np.zeros((2, 2, len(values)), dtype), 1, 1, 1, 1, value=values)

    border = np.concatenate([result[0], result[-1], result[:, 0], result[:, -1]])
    np.testing.assert_array_equal(border, np.tile(np.array(expected, dtype), (len(border), 1)))


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_copy_make_border_saturates_64_bit_integer_fills(dtype: type) -> None:
    limits = np.iinfo(dtype)
    values = (float(limits.max), 2.0 * float(limits.max), 2.0 * float(limits.min) - 5, 2.7, 0)

    result = albucore.copy_make_border(np.zeros((2, 2, len(values)), dtype), 1, 0, 0, 0, value=values)

    np.testing.assert_array_equal(result[0, 0], np.array([limits.max, limits.max, limits.min, 3, 0], dtype))
