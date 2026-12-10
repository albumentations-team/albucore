"""OpenCV reads one-element arrays as scalars; results must match the same pixel in a larger image."""

from collections.abc import Callable

import numpy as np
import pytest

import albucore

_OPERATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "convert_to_uint8": lambda img: albucore.convert_dtype(img, np.uint8),
    "median_blur": lambda img: albucore.median_blur(img, 7),
    "normalize_per_channel": lambda img: albucore.normalize_per_image(img, "image_per_channel"),
    "multiply_integer": lambda img: albucore.multiply(img, 2),
}


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("name", _OPERATIONS)
def test_one_pixel_matches_larger_image(name: str, dtype: type[np.generic]) -> None:
    value = 85 if dtype == np.uint8 else 1 / 3
    operation = _OPERATIONS[name]

    result = operation(np.full((1, 1, 1), value, dtype))

    np.testing.assert_allclose(result, operation(np.full((8, 8, 1), value, dtype))[:1, :1], rtol=0, atol=1e-3)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_one_pixel_outputs_are_written(dtype: type[np.generic]) -> None:
    image = np.full((1, 1, 1), 1 / 3, dtype)
    converted = np.zeros((1, 1, 1), np.uint8)
    normalized = np.full((1, 1, 1), 7, np.float32)
    multiplied = np.zeros((1, 1, 1), np.uint8)

    albucore.convert_dtype(image, np.uint8, out=converted)
    albucore.normalize_per_image(image.astype(np.float32), "image_per_channel", out=normalized)
    albucore.multiply(np.full((1, 1, 1), 40, np.uint8), 2, out=multiplied)

    assert converted.item() == 85
    assert normalized.item() == 0
    assert multiplied.item() == 80


@pytest.mark.parametrize("ksize", [7, 9, 15])
@pytest.mark.parametrize("spatial", [(1, 1), (4, 16), (16, 4), (16, 16), (96, 128)])
def test_two_channel_median_blur_matches_per_channel(spatial: tuple[int, int], ksize: int) -> None:
    image = np.random.default_rng(0).integers(0, 256, (*spatial, 2), np.uint8)
    expected = np.concatenate([albucore.median_blur(image[..., c : c + 1].copy(), ksize) for c in range(2)], axis=-1)

    np.testing.assert_array_equal(albucore.median_blur(image, ksize), expected)
