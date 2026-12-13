import sys

import numpy as np
import pytest

from albucore import add, arithmetic
from albucore.utils import convert_value


@pytest.mark.parametrize("layout", ["dense", "crop", "flipped"])
@pytest.mark.parametrize("output", ["allocate", "separate", "alias", "strided"])
@pytest.mark.parametrize("broadcast", [False, True])
def test_add_shared_uint8_float32_field(layout: str, output: str, broadcast: bool) -> None:
    rng = np.random.default_rng(137)
    source = rng.integers(0, 256, (81, 91, 3), dtype=np.uint8)
    image = source[:, 2:-2]
    if layout == "dense":
        image = image.copy()
    elif layout == "flipped":
        image = image[:, ::-1]
    before = image.copy()
    plane = rng.normal(0, 112.2, (*image.shape[:2], 1)).astype(np.float32)
    plane_before = plane.copy()
    field = np.broadcast_to(plane, image.shape)
    expected = add(image, field.copy())
    destination = None
    if output == "alias":
        destination = image
    elif output == "separate":
        destination = np.full_like(image, 137)
    elif output == "strided":
        destination = np.full_like(source, 137)[:, 2:-2]

    result = add(image, field if broadcast else plane, out=destination)

    np.testing.assert_array_equal(result, expected, strict=True)
    np.testing.assert_array_equal(plane, plane_before, strict=True)
    if destination is not None:
        assert result is destination
    if output != "alias":
        np.testing.assert_array_equal(image, before, strict=True)


@pytest.mark.parametrize("output", ["allocate", "separate", "alias", "strided"])
@pytest.mark.parametrize("crop", [False, True])
def test_add_uint8_rgb_channel_vector_preserves_truncation_and_output(output: str, crop: bool) -> None:
    source = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None], (4, 256, 3)).copy()
    image = source[:, 1:-1] if crop else source
    before = image.copy()
    offsets = np.array([99.9, -99.9, -0.9], dtype=np.float32)
    expected = np.clip(image.astype(np.int16) + np.array([99, -99, 0], dtype=np.int16), 0, 255).astype(np.uint8)

    destination = None
    if output == "alias":
        destination = image
    elif output == "separate":
        destination = np.empty_like(image)
    elif output == "strided":
        destination = np.empty((*image.shape[:2], 6), dtype=np.uint8)[..., ::2]
    else:
        image.setflags(write=False)

    result = add(image, offsets, out=destination)

    np.testing.assert_array_equal(result, expected, strict=True)
    if destination is not None:
        assert result is destination
    if output != "alias":
        np.testing.assert_array_equal(image, before, strict=True)


def test_add_uint8_rgb_channel_vector_truncates_extended_precision() -> None:
    one = np.longdouble(1)
    almost_one = np.nextafter(one, np.longdouble(0))
    offsets = np.array([almost_one, -almost_one, one], dtype=np.longdouble)
    image = np.full((4, 5, 3), 137, dtype=np.uint8)

    result = add(image, offsets)

    expected = image.copy()
    expected[..., 2] = 138
    np.testing.assert_array_equal(result, expected, strict=True)


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 1, 1, 1)])
@pytest.mark.parametrize(("value", "expected"), [(5.9, 142), (-5.9, 132), (500, 255), (-500, 0)])
@pytest.mark.parametrize("output", ["allocate", "separate", "alias"])
def test_add_uint8_single_element_scalar(shape: tuple[int, ...], value: float, expected: int, output: str) -> None:
    image = np.full(shape, 137, dtype=np.uint8)
    destination = {"allocate": None, "separate": np.empty_like(image), "alias": image}[output]

    result = add(image, value, out=destination)

    np.testing.assert_array_equal(result, np.full(shape, expected, dtype=np.uint8), strict=True)
    if destination is not None:
        assert result is destination


@pytest.mark.parametrize("offset", [0.0, 40_000.0])
@pytest.mark.parametrize("output", ["allocate", "separate", "alias"])
@pytest.mark.parametrize("shape", [(65, 64), (257, 300), (2, 2048)])
def test_add_shared_uint8_field_in_bands(shape: tuple[int, int], output: str, offset: float) -> None:
    rng = np.random.default_rng(137)
    image = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
    field = rng.normal(0, 112.2, (*shape, 1)).astype(np.float32)
    field[-1, -1] += offset
    expected = np.clip(image + np.trunc(field).astype(np.int64), 0, 255).astype(np.uint8)
    destination = {"allocate": None, "separate": np.empty_like(image), "alias": image}[output]

    result = add(image, field, out=destination)

    np.testing.assert_array_equal(result, expected, strict=True)


@pytest.mark.parametrize(
    "value",
    [-500.75, 500.75, -32768.5, -32769.0, 32767.5, 32768.0, -(2**31), float("inf"), float("nan")],
)
def test_add_shared_uint8_field_preserves_saturation(value: float) -> None:
    image = np.full((65, 65, 3), 137, dtype=np.uint8)
    field = np.full((65, 65, 1), value, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        expected = add(image, np.broadcast_to(field, image.shape).copy())
        result = add(image, field)
    np.testing.assert_array_equal(result, expected, strict=True)


@pytest.mark.parametrize(
    "img, value, expected_output",
    [
        (
            np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.uint8),
            2.0,
            np.array([[[3, 4, 5], [6, 7, 8]], [[9, 10, 11], [12, 13, 14]]], dtype=np.uint8),
        ),
        (
            np.full((2, 2, 3), 254, dtype=np.uint8),
            2,
            np.full((2, 2, 3), 255, dtype=np.uint8),
        ),
        (
            255 * np.ones((2, 2, 3), dtype=np.uint8),
            2 * np.ones((2, 2, 3), dtype=np.uint8),
            255 * np.ones((2, 2, 3), dtype=np.uint8),
        ),
        (
            254 * np.ones((2, 2, 3), dtype=np.uint8),
            np.array([2, 2, 2]),
            255 * np.ones((2, 2, 3), dtype=np.uint8),
        ),
        (
            np.ones((2, 2, 3), dtype=np.uint8),
            -1,
            np.zeros((2, 2, 3), dtype=np.uint8),
        ),
        (
            np.ones((2, 2, 3), dtype=np.uint8),
            np.array([-1, -2, -3]),
            np.zeros((2, 2, 3), dtype=np.uint8),
        ),
        (
            np.ones((2, 2, 3), dtype=np.uint8),
            -2 * np.ones((2, 2, 3), dtype=np.int8),
            np.zeros((2, 2, 3), dtype=np.uint8),
        ),
        ((254 * np.ones((2, 2), dtype=np.uint8))[..., None], 2.0, (255 * np.ones((2, 2), dtype=np.uint8))[..., None]),
        (
            np.full((2, 2), 254, dtype=np.uint8)[..., None],
            (3 * np.ones((2, 2), dtype=np.uint8))[..., None],
            np.full((2, 2), 255, dtype=np.uint8)[..., None],
        ),
        (np.ones((2, 2), dtype=np.uint8)[..., None], -1, np.zeros((2, 2), dtype=np.uint8)[..., None]),
        (
            np.full((2, 2, 5), 254, dtype=np.uint8),
            2.0,
            np.full((2, 2, 5), 255, dtype=np.uint8),
        ),
        (
            np.full((2, 2, 5), 254, dtype=np.uint8),
            (3 * np.ones((2, 2, 5))).astype(np.uint8),
            np.full((2, 2, 5), 255, dtype=np.uint8),
        ),
        (
            np.full((2, 2, 5), 254, dtype=np.uint8),
            np.array([2.0] * 5),
            np.full((2, 2, 5), 255, dtype=np.uint8),
        ),
        (
            (np.ones((2, 2, 5))).astype(np.uint8),
            -1.0,
            np.zeros((2, 2, 5), dtype=np.uint8),
        ),
        (
            np.ones((2, 2, 5), dtype=np.uint8),
            np.array([-3.5] * 5),
            np.zeros((2, 2, 5), dtype=np.uint8),
        ),
        (
            np.ones((2, 2, 5), dtype=np.uint8),
            -2 * (np.ones((2, 2, 5), dtype=np.int16)),
            np.zeros((2, 2, 5), dtype=np.uint8),
        ),
        (
            np.array([[[10, 20, 30], [40, 50, 60]], [[70, 80, 90], [100, 110, 120]]], dtype=np.uint8),
            -5.0,
            np.array([[[5, 15, 25], [35, 45, 55]], [[65, 75, 85], [95, 105, 115]]], dtype=np.uint8),
        ),
        (
            np.array([[[10, 20, 30], [40, 50, 60]], [[70, 80, 90], [100, 110, 120]]], dtype=np.uint8),
            -5,
            np.array([[[5, 15, 25], [35, 45, 55]], [[65, 75, 85], [95, 105, 115]]], dtype=np.uint8),
        ),
        (
            np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.uint8),
            np.array([0.5, 1.5, 2.0], dtype=np.float32),
            np.array([[[1, 3, 5], [4, 6, 8]], [[7, 9, 11], [10, 12, 14]]], dtype=np.uint8),
        ),
        (
            np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.uint8),
            np.array([0.5, -1.5, 2.0], dtype=np.float32),
            np.array([[[1, 1, 5], [4, 4, 8]], [[7, 7, 11], [10, 10, 14]]], dtype=np.uint8),
        ),
        (
            np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.uint8),
            np.array([[[1, 0.5, 0.25], [0.5, 1, 1.5]], [[1.5, 2, 0.5], [0.25, 0.75, 1]]], dtype=np.float32),
            np.array([[[2, 2, 3], [4, 6, 7]], [[8, 10, 9], [10, 11, 13]]], dtype=np.uint8),
        ),
        (
            np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.uint8),
            np.array([[[1, -0.5, 0.25], [-0.5, 1, -1.5]], [[-1.5, 2, 0.5], [0.25, -0.75, 1]]], dtype=np.float32),
            np.array([[[2, 2, 3], [4, 6, 5]], [[6, 10, 9], [10, 11, 13]]], dtype=np.uint8),
        ),
        (
            np.array([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], [[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]]], dtype=np.float32),
            0.2,
            np.array([[[0.3, 0.4, 0.5], [0.6, 0.7, 0.8]], [[0.9, 1.0, 1.1], [1.2, 1.3, 1.4]]], dtype=np.float32),
        ),
        (
            np.array([[[0.2, 0.4, 0.6], [0.8, 1.0, 1.2]], [[1.4, 1.6, 1.8], [2.0, 2.2, 2.4]]], dtype=np.float32),
            -0.2,
            np.array([[[0.0, 0.2, 0.4], [0.6, 0.8, 1.0]], [[1.2, 1.4, 1.6], [1.8, 2.0, 2.2]]], dtype=np.float32),
        ),
        (
            np.array([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], [[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]]], dtype=np.float32),
            np.array([0.5, 1.5, 2.0], dtype=np.float32),
            np.array([[[0.6, 1.7, 2.3], [0.9, 2.0, 2.6]], [[1.2, 2.3, 2.9], [1.5, 2.6, 3.2]]], dtype=np.float32),
        ),
        (
            np.array([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], [[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]]], dtype=np.float32),
            np.array([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], [[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]]], dtype=np.float32),
            np.array([[[0.2, 0.4, 0.6], [0.8, 1.0, 1.2]], [[1.4, 1.6, 1.8], [2.0, 2.2, 2.4]]], dtype=np.float32),
        ),
        (
            np.array([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], [[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]]], dtype=np.float32),
            np.array([0.5, -0.2, 0.1], dtype=np.float32),
            np.array([[[0.6, 0.0, 0.4], [0.9, 0.3, 0.7]], [[1.2, 0.6, 1.0], [1.5, 0.9, 1.3]]], dtype=np.float32),
        ),
        (
            np.array([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], [[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]]], dtype=np.float32),
            np.array([[[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6]], [[-0.7, 0.8, -0.9], [1.0, -1.1, 1.2]]], dtype=np.float32),
            np.array([[[0.2, 0.0, 0.6], [0.0, 1.0, 0.0]], [[0.0, 1.6, 0.0], [2.0, 0.0, 2.4]]], dtype=np.float32),
        ),
        (
            np.array([[[100, 150, 200], [250, 255, 100]], [[50, 75, 125], [175, 200, 225]]], dtype=np.uint8),
            60,
            np.array([[[160, 210, 255], [255, 255, 160]], [[110, 135, 185], [235, 255, 255]]], dtype=np.uint8),
        ),
        (
            np.array([[[100, 150, 200], [250, 255, 100]], [[50, 75, 125], [175, 200, 225]]], dtype=np.uint8),
            -60,
            np.array([[[40, 90, 140], [190, 195, 40]], [[0, 15, 65], [115, 140, 165]]], dtype=np.uint8),
        ),
        (
            np.array([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], [[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]]], dtype=np.float32),
            1.0,
            np.array([[[1.1, 1.2, 1.3], [1.4, 1.5, 1.6]], [[1.7, 1.8, 1.9], [2.0, 2.1, 2.2]]], dtype=np.float32),
        ),
    ],
)
def test_add_consistency(img, value, expected_output):
    original = img.copy()
    result = add(img, value)

    np.testing.assert_allclose(result, expected_output, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(img, original)
    assert result.shape == img.shape
    assert result.dtype == img.dtype


@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize("out_mode", ["allocated", "alias", "strided"])
@pytest.mark.parametrize("layout", ["dense", "flipped"])
@pytest.mark.parametrize("extreme", [False, True])
def test_uint8_add_float32_field_preserves_truncation_and_saturation(
    channels: int,
    out_mode: str,
    extreme: bool,
    layout: str,
) -> None:
    image = np.resize(np.array([0, 1, 127, 254, 255], dtype=np.uint8), (17, 19, channels))
    if layout == "flipped":
        image = image[:, ::-1]
    values = [-256.75, -255.5, -127.9, -1.9, -0.9, 0.9, 1.9, 127.9, 255.5, 256.75]
    if extreme:
        values += [np.inf, -np.inf, float(2**31), float(-(2**31))]
    field = np.resize(np.array(values, dtype=np.float32), image.shape)
    expected = np.clip(image.astype(np.float32) + np.trunc(field), 0, 255).astype(np.uint8)
    out = None
    if out_mode == "alias":
        out = image
    elif out_mode == "strided":
        out = np.empty((17, 38, channels), dtype=np.uint8)[:, ::2]

    actual = add(image, field, out=out)

    if out is not None:
        assert actual is out
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_uint8_mixed_depth_add_large_crop_with_explicit_output() -> None:
    image = np.resize(np.array([0, 1, 127, 254, 255], dtype=np.uint8), (1025, 1026, 1))[:, 1:-1]
    field = np.resize(np.array([-255.5, -1.9, -0.9, 0.9, 1.9, 255.5], dtype=np.float32), image.shape)
    expected = np.clip(image.astype(np.float32) + np.trunc(field), 0, 255).astype(np.uint8)
    out = np.empty_like(image)

    assert add(image, field, out=out) is out
    np.testing.assert_array_equal(out, expected, strict=True)


@pytest.mark.parametrize("value", [0, 2, 255])
def test_add_uint8_single_channel_vector_preserves_output_contract(value: int) -> None:
    image = np.array([0, 1, 254, 255], dtype=np.uint8).reshape(1, 4, 1)
    original = image.copy()
    vector = np.array([value], dtype=np.uint8)
    expected = np.minimum(original.astype(np.uint16) + value, 255).astype(np.uint8)

    result = add(image, vector)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, original)

    destination = original.copy()
    returned = add(destination, vector, out=destination)

    assert returned is destination
    np.testing.assert_array_equal(destination, expected)


@pytest.mark.parametrize(
    "shape",
    [
        (64, 64, 1),
        (128, 160, 1),
        (128, 160, 3),
        (128, 160, 9),
        (1, 128, 160, 1),
        (2, 128, 80, 1),
        (1, 2, 128, 80, 1),
        (1, 128, 160, 3),
        (2, 64, 80, 3),
        (1, 2, 64, 80, 3),
    ],
)
@pytest.mark.parametrize("output_mode", ["allocate", "separate", "image", "field"])
def test_add_float16_contiguous_field_matches_wide_reference_and_output_aliases(
    shape: tuple[int, ...],
    output_mode: str,
) -> None:
    rng = np.random.default_rng(137)
    image = rng.random(shape, dtype=np.float32).astype(np.float16)
    value = rng.random(shape, dtype=np.float32).astype(np.float16)
    expected = (image.astype(np.float32) + value.astype(np.float32)).astype(np.float16)
    source = image.copy()
    control = value.copy()

    if output_mode == "allocate":
        out = None
    elif output_mode == "separate":
        out = np.empty_like(source)
    elif output_mode == "image":
        out = source
    else:
        out = control

    result = add(source, control, out=out)

    assert result.shape == shape
    assert result.dtype == np.float16
    np.testing.assert_array_equal(result, expected)
    if out is not None:
        assert result is out
    if output_mode != "image":
        np.testing.assert_array_equal(source, image)
    if output_mode != "field":
        np.testing.assert_array_equal(control, value)


@pytest.mark.parametrize("shape", [(128, 160, 1), (128, 160, 3)])
@pytest.mark.parametrize("value", [0.125, 1.5, 0.1])
@pytest.mark.parametrize("output_mode", ["allocate", "separate", "image"])
def test_add_float16_scalar_preserves_half_control_rounding_and_output_aliases(
    shape: tuple[int, int, int],
    value: float,
    output_mode: str,
) -> None:
    image = np.random.default_rng(137).uniform(0.1, 0.9, shape).astype(np.float16)
    half_control = np.float32(np.float16(value))
    expected = (image.astype(np.float32) + half_control).astype(np.float16)
    source = image.copy()
    out = None if output_mode == "allocate" else np.empty_like(source) if output_mode == "separate" else source

    result = add(source, value, out=out)

    assert result.shape == shape
    assert result.dtype == np.float16
    np.testing.assert_array_equal(result, expected)
    if out is not None:
        assert result is out
    if output_mode != "image":
        np.testing.assert_array_equal(source, image)


@pytest.mark.parametrize("output_mode", ["allocate", "alias", "separate"])
def test_add_float16_numkong_scalar_matches_all_non_nan_binary16_values(
    monkeypatch: pytest.MonkeyPatch,
    output_mode: str,
) -> None:
    monkeypatch.setattr(arithmetic, "_NUMKONG_FLOAT16_SCALAR_MIN_ELEMENTS", arithmetic._NUMKONG_FLOAT16_MIN_ELEMENTS)
    monkeypatch.setattr(arithmetic, "_NUMKONG_FLOAT16_ADD_MAX_ELEMENTS", sys.maxsize)
    calls: list[tuple[float, float]] = []
    original_scale = arithmetic.nk.scale

    def scale_spy(image: np.ndarray, **kwargs: float | np.ndarray) -> np.ndarray:
        calls.append((kwargs["alpha"], kwargs["beta"]))
        return original_scale(image, **kwargs)

    monkeypatch.setattr(arithmetic.nk, "scale", scale_spy)
    bits = np.arange(1 << 16, dtype=np.uint16)
    exponent = bits & np.uint16(0x7C00)
    mantissa = bits & np.uint16(0x03FF)
    non_nan_bits = bits[~((exponent == 0x7C00) & (mantissa != 0))]
    image = np.resize(non_nan_bits, (256, 256, 1)).view(np.float16)
    scalar = 0.875
    with np.errstate(over="ignore"):
        expected = (image.astype(np.float32) + np.float32(scalar)).astype(np.float16)

    original = image.view(np.uint16).copy()
    destination = image if output_mode == "alias" else np.empty_like(image) if output_mode == "separate" else None
    result = add(image, scalar, out=destination)

    if destination is not None:
        assert result is destination
    if output_mode != "alias":
        np.testing.assert_array_equal(image.view(np.uint16), original)
    assert result.shape == image.shape
    assert result.dtype == image.dtype
    assert calls == [(1.0, scalar)]
    np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
    np.testing.assert_array_equal(np.isinf(result), np.isinf(expected))
    np.testing.assert_array_equal(np.signbit(result[np.isinf(result)]), np.signbit(expected[np.isinf(expected)]))
    finite = np.isfinite(result) & np.isfinite(expected)
    np.testing.assert_array_equal(result[finite].view(np.uint16), expected[finite].view(np.uint16))


@pytest.mark.parametrize("output_mode", ["allocate", "separate", "image", "field"])
def test_add_uint8_single_channel_full_field_preserves_output_aliases(output_mode: str) -> None:
    image = np.array([0, 1, 254, 255], dtype=np.uint8).reshape(1, 4, 1)
    value = np.full(image.shape, 2, dtype=np.uint8)
    expected = np.minimum(image.astype(np.uint16) + value.astype(np.uint16), 255).astype(np.uint8)
    source = image.copy()
    control = value.copy()

    if output_mode == "allocate":
        out = None
    elif output_mode == "separate":
        out = np.empty_like(source)
    elif output_mode == "image":
        out = source
    else:
        out = control

    result = add(source, control, out=out)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)
    if out is not None:
        assert result is out
    if output_mode != "image":
        np.testing.assert_array_equal(source, image)
    if output_mode != "field":
        np.testing.assert_array_equal(control, value)


def test_add_float32_full_field_supports_exact_output_aliases() -> None:
    rng = np.random.default_rng(137)
    image = rng.random((8, 11, 1), dtype=np.float32)
    value = rng.random(image.shape, dtype=np.float32)
    expected = image + value

    image_output = image.copy()
    assert add(image_output, value, out=image_output) is image_output
    np.testing.assert_array_equal(image_output, expected)

    value_output = value.copy()
    assert add(image, value_output, out=value_output) is value_output
    np.testing.assert_array_equal(value_output, expected)


@pytest.mark.parametrize("img_dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("num_channels", [1, 3, 5])
@pytest.mark.parametrize(
    "value",
    [
        1.5,
        np.array([1.4]),
        np.array([2.0, 1.0, 0.5, 1.5, 1.1], np.float32),
        np.array([2.0, 1.0, 0.5, 1.5, 1.1, 2.0], np.float32),
    ],
)
@pytest.mark.parametrize("is_contiguous", [True, False])
def test_add(img_dtype, num_channels, value, is_contiguous):
    np.random.seed(0)

    height, width = 9, 11

    if is_contiguous:
        if img_dtype == np.uint8:
            img = np.random.randint(0, 256, size=(height, width, num_channels), dtype=img_dtype)
        else:
            img = np.random.rand(height, width, num_channels).astype(img_dtype)
    elif img_dtype == np.uint8:
        img = np.random.randint(0, 256, size=(num_channels, height, width), dtype=img_dtype).transpose(1, 2, 0)
    else:
        img = np.random.rand(num_channels, height, width).astype(img_dtype).transpose(1, 2, 0)

    original_image = img.copy()

    processed_value = convert_value(value, num_channels)

    result = add(img, value)
    assert result.shape == img.shape
    assert result.dtype == img.dtype
    control = np.asarray(processed_value, dtype=np.float32)
    if img_dtype == np.uint8:
        control = np.trunc(control)
    expected = np.add(img.astype(np.float32), control)
    if img_dtype == np.uint8:
        expected = np.clip(expected, 0, 255).astype(np.uint8)
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(img, original_image)


@pytest.mark.parametrize("value", [20.0, -20.0, 300.0, -300.0, 0.7, -0.7, 255.9, -255.9])
@pytest.mark.parametrize("shape", [(5, 7, 1), (5, 7, 3), (5, 7, 4), (5, 7, 9), (2, 5, 7, 3)])
@pytest.mark.parametrize("layout", ["contiguous", "row_crop"])
@pytest.mark.parametrize("destination", ["none", "separate", "strided", "image"])
def test_add_uint8_scalar_truncates_offset_and_saturates(
    value: float,
    shape: tuple[int, ...],
    layout: str,
    destination: str,
) -> None:
    rng = np.random.default_rng(23)
    if layout == "row_crop":
        backing = rng.integers(0, 256, (*shape[:-3], shape[-3] + 2, shape[-2] + 3, shape[-1]), dtype=np.uint8)
        image = backing[..., 1 : 1 + shape[-3], 2 : 2 + shape[-2], :]
    else:
        image = rng.integers(0, 256, shape, dtype=np.uint8)
    image[..., 0, 0, :] = (0, 255, *([128] * (shape[-1] - 2)))[: shape[-1]]
    expected = np.clip(image.astype(np.int64) + int(value), 0, 255).astype(np.uint8)
    original = image.copy()

    if destination == "none":
        result = add(image, value)
        np.testing.assert_array_equal(image, original)
    elif destination == "separate":
        out = np.empty(shape, dtype=np.uint8)
        result = add(image, value, out=out)
        assert result is out
    elif destination == "strided":
        out = np.empty((*shape[:-1], shape[-1] * 2), dtype=np.uint8)[..., ::2]
        result = add(image, value, out=out)
        assert result is out
    else:
        result = add(image, value, out=image)
        assert result is image

    assert result.shape == shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("shape", [(23, 29, 3), (23, 29, 9), (3, 23, 29, 3), (3, 23, 29, 1)])
@pytest.mark.parametrize("output", ["allocate", "separate", "alias"])
def test_add_uint8_same_shape_field_uses_opencv_rows(
    shape: tuple[int, ...],
    output: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(12)
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    field = rng.integers(0, 256, shape, dtype=np.uint8)
    expected = np.minimum(image.astype(np.int32) + field, 255).astype(np.uint8)
    destination = {"allocate": None, "separate": np.full_like(image, 5), "alias": image}[output]
    monkeypatch.setattr(arithmetic, "_blend_numkong", pytest.fail)

    result = add(image, field, out=destination)

    np.testing.assert_array_equal(result, expected, strict=True)
    if destination is not None:
        assert result is destination


def test_add_uint8_same_shape_strided_field_keeps_numkong_blend() -> None:
    rng = np.random.default_rng(13)
    wide = rng.integers(0, 256, (23, 58, 3), dtype=np.uint8)
    image = wide[:, ::2]
    field = rng.integers(0, 256, image.shape, dtype=np.uint8)
    expected = np.minimum(image.astype(np.int32) + field, 255).astype(np.uint8)

    np.testing.assert_array_equal(add(image, field), expected, strict=True)


@pytest.mark.parametrize("shape", [(37, 41, 3), (2, 37, 41, 3), (2, 3, 17, 19, 3)])
@pytest.mark.parametrize("controls", [[10, 20, 30], [0.0, 255.9, 7.7], [-10, 20, -30], [-3.5, -20, -30], [300, 5, 5]])
@pytest.mark.parametrize("output", ["allocate", "separate"])
def test_add_uint8_rgb_vector_routes_by_sign(
    shape: tuple[int, ...],
    controls: list[float],
    output: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(11)
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    value = np.array(controls, dtype=np.float32)
    expected = arithmetic._apply_lut(image, value, "add")
    destination = np.full_like(image, 7) if output == "separate" else None
    calls = []
    real_add = arithmetic.cv2.add

    def spy(*args: object, **kwargs: object) -> np.ndarray:
        calls.append(1)
        return real_add(*args, **kwargs)

    monkeypatch.setattr(arithmetic.cv2, "add", spy)

    result = add(image, value, out=destination)

    np.testing.assert_array_equal(result, expected, strict=True)
    if destination is not None:
        assert result is destination
    opencv_expected = all(0 <= np.trunc(control) <= 255 for control in controls)
    assert bool(calls) == opencv_expected


@pytest.mark.parametrize("shape", [(128, 160, 9), (32, 48, 9), (2, 64, 96, 9)])
@pytest.mark.parametrize("exact_controls", [True, False])
@pytest.mark.parametrize("output_mode", ["allocate", "out_separate", "out_img", "strided_out"])
def test_add_float16_c9_row_vector(
    shape: tuple[int, ...],
    exact_controls: bool,
    output_mode: str,
) -> None:
    rng = np.random.default_rng(362)
    img = rng.uniform(-1.0, 1.0, shape).astype(np.float16)
    img[..., 0, 0] = np.float16(6e-8)
    img[..., 0, 1] = np.float16(-0.0)
    img[..., 0, 2] = np.inf
    img[..., 0, 3] = -np.inf

    if exact_controls:
        vec = np.linspace(0.875, 1.125, 9, dtype=np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            expected = np.add(img, vec.astype(np.float16))
    else:
        vec = np.linspace(0.81, 1.17, 9, dtype=np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            expected = np.empty_like(img)
            np.add(img, vec, dtype=np.float32, out=expected, casting="unsafe")

    if output_mode == "out_separate":
        out = np.empty_like(img)
    elif output_mode == "out_img":
        out = img.copy()
        img = out
    elif output_mode == "strided_out":
        backing = np.empty((*shape[:-2], shape[-2] * 2, 9), dtype=np.float16)
        out = backing[..., ::2, :]
    else:
        out = None

    result = add(img, vec, out=out)
    assert result.dtype == np.float16
    if out is not None:
        assert result is out
    np.testing.assert_array_equal(result, expected)
