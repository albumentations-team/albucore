"""Nearest remap with float maps picks the same source pixels for every channel count."""

import cv2
import numpy as np
import pytest
import torch

from albucore.geometric import remap

_HEIGHT, _WIDTH = 32, 48
_MAP_SHAPE = (24, 40)
_BORDERS = (
    cv2.BORDER_CONSTANT,
    cv2.BORDER_REPLICATE,
    cv2.BORDER_REFLECT,
    cv2.BORDER_REFLECT_101,
    cv2.BORDER_WRAP,
)


def _tie_maps() -> tuple[np.ndarray, np.ndarray]:
    """Coordinates on and next to half pixels, including positions outside the source."""
    rng = np.random.default_rng(0)
    offsets = rng.choice([-0.01, -1e-4, 0.0, 1e-4, 0.01], (2, *_MAP_SHAPE))
    map_x = rng.integers(-5, _WIDTH + 5, _MAP_SHAPE) + 0.5 + offsets[0]
    map_y = rng.integers(-5, _HEIGHT + 5, _MAP_SHAPE) + 0.5 + offsets[1]
    return map_x.astype(np.float32), map_y.astype(np.float32)


def _image(dtype: type[np.generic], channels: int) -> np.ndarray:
    values = np.random.default_rng(1).integers(0, 256, (_HEIGHT, _WIDTH, channels), np.uint8)
    return values if dtype == np.uint8 else (values / 255).astype(dtype)


@pytest.mark.parametrize("border_mode", _BORDERS)
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [1, 2, 4, 5, 129, 130])
def test_nearest_remap_matches_three_channels(channels: int, dtype: type[np.generic], border_mode: int) -> None:
    map_x, map_y = _tie_maps()
    image = _image(dtype, channels)
    reference_channels = np.arange(channels)[:, None] + np.arange(3)

    result = remap(image, map_x, map_y, cv2.INTER_NEAREST, border_mode)

    expected = np.stack(
        [
            remap(image[..., group % channels].copy(), map_x, map_y, cv2.INTER_NEAREST, border_mode)[..., 0]
            for group in reference_channels
        ],
        axis=-1,
    )
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("border_value", [7, 300, 2.5, (11, 22), np.array([33, 44])])
def test_two_channel_uint8_nearest_remap_border_value(border_value: float | tuple[float, ...] | np.ndarray) -> None:
    map_x, map_y = _tie_maps()
    image = _image(np.uint8, 2)
    fixed_map = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2, nninterpolation=True)[0]
    channel_values = np.resize(border_value, 2).tolist()
    expected = cv2.remap(image, fixed_map, None, cv2.INTER_NEAREST, borderValue=channel_values)

    result = remap(image, map_x, map_y, cv2.INTER_NEAREST, border_value=border_value)

    np.testing.assert_array_equal(result, expected)


def test_two_channel_uint8_nearest_remap_ignores_long_border_vector() -> None:
    map_x, map_y = _tie_maps()
    image = _image(np.uint8, 2)

    result = remap(image, map_x, map_y, cv2.INTER_NEAREST, border_value=np.arange(1, 7))

    np.testing.assert_array_equal(result, remap(image, map_x, map_y, cv2.INTER_NEAREST, border_value=0))


@pytest.mark.parametrize("border_mode", [cv2.BORDER_REFLECT, cv2.BORDER_REFLECT_101, cv2.BORDER_WRAP])
@pytest.mark.parametrize("channels", [1, 4, 129, 130])
def test_nearest_remap_far_outside_the_source_matches_three_channels(channels: int, border_mode: int) -> None:
    map_x = np.linspace(-90_000, 90_000, 4_001, dtype=np.float32).reshape(1, -1)
    map_y = np.zeros_like(map_x)
    plane = _image(np.uint8, 1)
    reference = remap(np.dstack([plane] * 3), map_x, map_y, cv2.INTER_NEAREST, border_mode)[..., :1]

    result = remap(np.dstack([plane] * channels), map_x, map_y, cv2.INTER_NEAREST, border_mode)

    np.testing.assert_array_equal(result, np.dstack([reference] * channels))


@pytest.mark.parametrize("layout", ["CHW", "NCHW"])
@pytest.mark.parametrize("channels", [1, 2])
def test_tensor_nearest_remap_matches_numpy(channels: int, layout: str) -> None:
    map_x, map_y = _tie_maps()
    image = _image(np.uint8, channels)
    expected = torch.from_numpy(remap(image, map_x, map_y, cv2.INTER_NEAREST)).permute(2, 0, 1)
    tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()
    if layout == "NCHW":
        tensor, expected = tensor[None], expected[None]

    result = remap(tensor, map_x, map_y, cv2.INTER_NEAREST, layout=layout)

    assert torch.equal(result, expected)


def test_two_channel_uint8_nearest_remap_strided_input_and_dst() -> None:
    map_x, map_y = _tie_maps()
    image = _image(np.uint8, 2)
    expected = remap(image, map_x, map_y, cv2.INTER_NEAREST)
    padded = np.zeros((_MAP_SHAPE[0], _MAP_SHAPE[1] + 3, 2), np.uint8)
    destination = padded[:, : _MAP_SHAPE[1]]

    result = remap(image[..., ::-1], map_x, map_y, cv2.INTER_NEAREST, dst=destination)

    assert result is destination
    np.testing.assert_array_equal(destination, expected[..., ::-1])
    assert not padded[:, _MAP_SHAPE[1] :].any()


@pytest.mark.parametrize("channels", [1, 2, 3, 4, 9])
@pytest.mark.parametrize("border_value", [None, 0, 0.0, -0.0])
@pytest.mark.parametrize("dst_mode", ["none", "contiguous", "strided"])
def test_float16_nearest_remap_zero_fill_and_dst(
    channels: int,
    border_value: float | None,
    dst_mode: str,
) -> None:
    map_x, map_y = _tie_maps()
    image = _image(np.float16, channels)
    expected = remap(
        image.astype(np.float32),
        map_x,
        map_y,
        cv2.INTER_NEAREST,
        cv2.BORDER_CONSTANT,
        border_value,
    ).astype(np.float16)

    if dst_mode == "contiguous":
        dst = np.empty((*_MAP_SHAPE, channels), dtype=np.float16)
    elif dst_mode == "strided":
        dst = np.empty((*_MAP_SHAPE, channels * 2), dtype=np.float16)[..., ::2]
    else:
        dst = None

    result = remap(image, map_x, map_y, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT, border_value, dst=dst)

    if dst is not None:
        assert result is dst
    assert result.dtype == np.float16
    np.testing.assert_array_equal(result.view(np.uint16), expected.view(np.uint16))
