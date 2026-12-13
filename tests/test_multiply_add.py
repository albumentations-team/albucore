import numpy as np
import pytest
from numpy.typing import NDArray

from albucore import arithmetic, multiply_add


@pytest.mark.parametrize(
    "img, value, factor, expected_output",
    [
        (
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
            1.0,
            1.0,
            np.array([[2, 3], [4, 5]], dtype=np.uint8),
        ),
        (
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
            -1.0,
            2.0,
            np.array([[1, 3], [5, 7]], dtype=np.uint8),
        ),
        (np.array([[1, 2], [3, 4]], dtype=np.uint8), 1.0, 0.0, np.ones((2, 2))),
        (
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
            0.0,
            1.0,
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
        ),
        (
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
            2.0,
            0.5,
            np.array([[2, 3], [3, 4]], dtype=np.uint8),
        ),
        (
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
            0.0,
            0.0,
            np.array([[0, 0], [0, 0]], dtype=np.uint8),
        ),
        (
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
            0.0,
            1.0,
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
        ),
        (
            np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
            1.0,
            1.0,
            np.array([[1.1, 1.2], [1.3, 1.4]], dtype=np.float32),
        ),
        (
            np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
            0.5,
            0.5,
            np.array([[0.55, 0.6], [0.65, 0.7]], dtype=np.float32),
        ),
        (
            np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
            -0.1,
            0.5,
            np.array([[-0.05, 0], [0.05, 0.1]], dtype=np.float32),
        ),
    ],
)
def test_multiply_add_literal_values(img, value, factor, expected_output):
    result = multiply_add(img[..., np.newaxis], factor, value)
    np.testing.assert_allclose(result, expected_output[..., np.newaxis], atol=1e-6)



@pytest.mark.parametrize("img_dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("num_channels", [1, 3, 5])
@pytest.mark.parametrize(
    "value, factor",
    [
        (1.0, 0.0),
        (0.0, 1.0),
        (0.5, 0.5),
        (-0.2, 0.5),
        (1.0, 1.0),
        (2.0, 0.5),
    ],
)
@pytest.mark.parametrize("is_contiguous", [True, False])
def test_multiply_add(img_dtype, num_channels, value, factor, is_contiguous):
    np.random.seed(0)
    height, width = 9, 11

    if is_contiguous:
        img = (
            np.random.randint(0, 256, size=(height, width, num_channels), dtype=img_dtype)
            if img_dtype == np.uint8
            else np.random.rand(height, width, num_channels).astype(img_dtype)
        )
    else:
        img = (
            np.random.randint(0, 256, size=(num_channels, height, width), dtype=img_dtype).transpose(1, 2, 0)
            if img_dtype == np.uint8
            else np.random.rand(num_channels, height, width).astype(img_dtype).transpose(1, 2, 0)
        )

    original_img = img.copy()

    result = multiply_add(img, factor, value)

    assert result.shape == original_img.shape
    assert result.dtype == original_img.dtype

    np.testing.assert_array_equal(img, original_img)

    expected = img.astype(np.float32) * np.float32(factor) + np.float32(value)
    if img_dtype == np.uint8:
        expected = np.clip(expected, 0, 255).astype(np.uint8)
    np.testing.assert_allclose(result, expected, atol=1e-6)


@pytest.mark.parametrize("output_mode", ["allocate", "alias", "output"])
def test_multiply_add_float16_numkong_scale_matches_all_non_nan_binary16_values(monkeypatch, output_mode) -> None:
    monkeypatch.setattr(arithmetic, "_NUMKONG_NEON", True)
    calls = []
    original_numkong = arithmetic._scale_numkong

    def record_numkong(
        img: NDArray[np.float16],
        factor: float,
        value: float,
        *,
        out: NDArray[np.float16] | None = None,
    ) -> NDArray[np.float16]:
        calls.append((factor, value))
        return original_numkong(img, factor, value, out=out)

    monkeypatch.setattr(arithmetic, "_scale_numkong", record_numkong)
    bits = np.arange(1 << 16, dtype=np.uint16)
    exponent = bits & np.uint16(0x7C00)
    mantissa = bits & np.uint16(0x03FF)
    non_nan_bits = bits[~((exponent == 0x7C00) & (mantissa != 0))]
    image = np.resize(non_nan_bits, (256, 256, 1)).view(np.float16)
    expected = (image.astype(np.float32) * np.float32(0.875) + np.float32(0.125)).astype(np.float16)

    original = image.view(np.uint16).copy()
    destination = image if output_mode == "alias" else np.empty_like(image) if output_mode == "output" else None
    result = multiply_add(image, np.float32(0.875), np.float32(0.125), out=destination)
    if destination is not None:
        assert result is destination
    if output_mode != "alias":
        np.testing.assert_array_equal(image.view(np.uint16), original)

    assert result.shape == image.shape
    assert result.dtype == image.dtype
    assert calls == [(0.875, 0.125)]
    np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
    np.testing.assert_array_equal(np.isinf(result), np.isinf(expected))
    np.testing.assert_array_equal(np.signbit(result[np.isinf(result)]), np.signbit(expected[np.isinf(expected)]))
    finite = np.isfinite(result) & np.isfinite(expected)
    np.testing.assert_array_equal(result[finite].view(np.uint16), expected[finite].view(np.uint16))


@pytest.mark.parametrize(("factor", "bias"), [(0.4, 0.6), (1.127, 0.07)])
def test_multiply_add_float16_numkong_skips_non_half_controls(monkeypatch, factor: float, bias: float) -> None:
    monkeypatch.setattr(arithmetic, "_NUMKONG_NEON", True)

    def fail_numkong(*args: object, **kwargs: object) -> np.ndarray:
        msg = "NumKong half scale requires controls exactly representable in float16."
        raise AssertionError(msg)

    monkeypatch.setattr(arithmetic, "_scale_numkong", fail_numkong)
    image = np.random.default_rng(710_011).uniform(-1, 1, (240, 320, 3)).astype(np.float16)
    expected = arithmetic.multiply_add_float16_torch(
        image,
        factor,
        bias,
        minimum_elements=arithmetic._TORCH_FLOAT16_COMPOUND_MIN_ELEMENTS,
    )
    assert expected is not None

    result = multiply_add(image, factor, bias)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("threshold", [1_024, 4_096], ids=["linux", "macos"])
@pytest.mark.parametrize(("factor", "bias"), [(1.1, 0.3), (0.4, -0.6)])
@pytest.mark.parametrize("output", ["allocate", "separate", "strided"])
def test_multiply_add_float16_inexact_scalars_switch_to_torch_at_platform_threshold(
    monkeypatch: pytest.MonkeyPatch,
    threshold: int,
    factor: float,
    bias: float,
    output: str,
) -> None:
    rng = np.random.default_rng(16)
    numpy_calls: list[int] = []
    real_ufunc = arithmetic._float16_numpy_ufunc

    def spy(*args: object, **kwargs: object) -> np.ndarray | None:
        numpy_calls.append(1)
        return real_ufunc(*args, **kwargs)

    for elements, torch_route in ((threshold - 3, False), (threshold, True)):
        image = rng.random((1, elements, 1), dtype=np.float32).astype(np.float16)
        destination = None
        if output == "separate":
            destination = np.empty_like(image)
        elif output == "strided":
            destination = np.empty((1, elements, 2), dtype=np.float16)[..., ::2]
        monkeypatch.setattr(arithmetic, "_TORCH_FLOAT16_COMPOUND_MIN_ELEMENTS", 1 << 40)
        numpy_result = multiply_add(image, factor, bias)
        monkeypatch.setattr(arithmetic, "_TORCH_FLOAT16_COMPOUND_MIN_ELEMENTS", 1)
        torch_result = multiply_add(image, factor, bias)
        monkeypatch.setattr(arithmetic, "_TORCH_FLOAT16_COMPOUND_MIN_ELEMENTS", threshold)
        monkeypatch.setattr(arithmetic, "_float16_numpy_ufunc", spy)
        numpy_calls.clear()

        result = multiply_add(image, factor, bias, out=destination)

        expected = torch_result if torch_route else numpy_result
        np.testing.assert_array_equal(result.view(np.uint16), expected.view(np.uint16), strict=True)
        if destination is not None:
            assert result is destination
        assert bool(numpy_calls) != torch_route
        # For unit-range images the routes differ by at most one half ULP of the larger of product and result.
        product = np.abs(image.astype(np.float32) * np.float32(factor)).astype(np.float16)
        spacing = np.spacing(np.maximum(product, np.abs(numpy_result))).astype(np.float32)
        difference = np.abs(numpy_result.astype(np.float32) - torch_result.astype(np.float32))
        assert np.all(difference <= spacing)


@pytest.mark.parametrize("case", ["all_zero", "signed_zero", "late_nonzero", "strided_late_nonzero"])
@pytest.mark.parametrize("output_mode", ["allocate", "out_img", "out_factor", "out_value"])
def test_multiply_add_zero_scan_edge_cases(case: str, output_mode: str) -> None:
    shape = (24, 32, 3)
    rng = np.random.default_rng(346)
    img = rng.uniform(-2.0, 2.0, shape).astype(np.float32)
    img[0, 0, 0] = np.inf
    img[0, 1, 0] = -np.inf

    if case == "all_zero":
        factor = np.zeros(shape, dtype=np.float32)
        value = np.zeros(shape, dtype=np.float32)
    elif case == "signed_zero":
        factor = np.full(shape, -0.0, dtype=np.float32)
        value = np.full(shape, -0.0, dtype=np.float32)
    elif case == "late_nonzero":
        factor = np.zeros(shape, dtype=np.float32)
        value = np.zeros(shape, dtype=np.float32)
        factor[-1, -1, -1] = 0.5
        value[-1, -2, -1] = 1.25
    else:
        factor_full = np.zeros((shape[0], shape[1] * 2, shape[2]), dtype=np.float32)
        value_full = np.zeros_like(factor_full)
        factor_full[-1, -2, -1] = 0.5
        value_full[-1, -4, -1] = 1.25
        factor = factor_full[:, ::2]
        value = value_full[:, ::2]

    expected = np.zeros_like(img) if case in ("all_zero", "signed_zero") else img * factor + value
    if output_mode == "out_img":
        out = img
    elif output_mode == "out_factor":
        out = factor
    elif output_mode == "out_value":
        out = value
    else:
        out = None

    result = multiply_add(img, factor, value, out=out)

    if out is not None:
        assert result is out
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("shape", "control_case"),
    [
        ((16, 24, 3), "inexact_f32_vectors"),
        ((12, 16, 9), "inexact_f32_vectors"),
        ((4, 12, 16, 3), "inexact_f32_vectors"),
        ((16, 24, 3), "f16_vectors_small"),
        ((16, 24, 3), "vector_factor_scalar_value"),
        ((16, 24, 3), "scalar_factor_vector_value"),
        ((16, 24, 3), "zero_and_subnormal"),
        ((16, 24, 3), "large_controls"),
        ((16, 24, 1), "single_channel"),
    ],
)
@pytest.mark.parametrize("output_mode", ["allocate", "out_separate", "out_img", "strided_img", "strided_out"])
def test_multiply_add_float16_channel_vector_rows(
    shape: tuple[int, ...],
    control_case: str,
    output_mode: str,
) -> None:
    rng = np.random.default_rng(345)
    img = rng.uniform(-2.0, 2.0, shape).astype(np.float16)
    channels = shape[-1]

    if control_case == "inexact_f32_vectors":
        factor: float | np.ndarray = np.linspace(0.3, 1.7, channels, dtype=np.float32)
        value: float | np.ndarray = np.linspace(-0.7, 0.9, channels, dtype=np.float32)
    elif control_case == "f16_vectors_small":
        factor = np.linspace(0.5, 1.5, channels, dtype=np.float16)
        value = np.linspace(-0.5, 0.5, channels, dtype=np.float16)
    elif control_case == "vector_factor_scalar_value":
        factor = np.array([1.1, 0.9, 1.3], dtype=np.float32)
        value = 0.25
    elif control_case == "scalar_factor_vector_value":
        factor = 1.15
        value = np.array([-0.1, 0.0, 0.3], dtype=np.float32)
    elif control_case == "zero_and_subnormal":
        img[..., 0] = np.float16(6e-8)
        factor = np.array([0.0, 1.0, 2.0], dtype=np.float32)
        value = np.array([0.0, -0.0, 1e-5], dtype=np.float32)
    elif control_case == "large_controls":
        factor = np.array([1e4, 65504.0, 1.0], dtype=np.float32)
        value = np.array([1.0, 1e4, 65504.0], dtype=np.float32)
    else:
        factor = np.array([1.1], dtype=np.float32)
        value = np.array([-0.2], dtype=np.float32)

    with np.errstate(over="ignore", invalid="ignore"):
        product = np.empty_like(img)
        np.multiply(img, factor, dtype=np.float32, out=product, casting="unsafe")
        expected = np.empty_like(img)
        np.add(product, value, dtype=np.float32, out=expected, casting="unsafe")

    if output_mode == "strided_img":
        img_buf = np.empty((*shape[:-2], shape[-2] * 2, channels), dtype=np.float16)
        img_buf[..., ::2, :] = img
        img_in = img_buf[..., ::2, :]
        out = None
    elif output_mode == "strided_out":
        img_in = img
        out_buf = np.empty((*shape[:-2], shape[-2] * 2, channels), dtype=np.float16)
        out = out_buf[..., ::2, :]
    elif output_mode == "out_separate":
        img_in = img
        out = np.empty_like(img)
    elif output_mode == "out_img":
        img_in = img.copy()
        out = img_in
    else:
        img_in = img
        out = None

    result = multiply_add(img_in, factor, value, out=out)

    if out is not None:
        assert result is out
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("control_kind", ["scalar", "vector", "full_field"])
@pytest.mark.parametrize("output_mode", ["allocate", "out_separate", "out_img"])
def test_multiply_add_half_tensor_owned_product(control_kind: str, output_mode: str) -> None:
    import torch

    rng = np.random.default_rng(351)
    img_np = rng.uniform(-2.0, 2.0, (2, 3, 16, 20)).astype(np.float16)
    img = torch.from_numpy(img_np.copy())

    if control_kind == "scalar":
        factor: float | np.ndarray | torch.Tensor = 1.25
        value: float | np.ndarray | torch.Tensor = 0.5
        expected_np = np.add(
            np.multiply(img_np, np.float16(1.25), dtype=np.float16), np.float16(0.5), dtype=np.float16
        )
    elif control_kind == "vector":
        factor_np = np.array([0.5, 1.25, 1.5], dtype=np.float32)
        value_np = np.array([-0.5, 0.25, 0.75], dtype=np.float32)
        factor = factor_np
        value = value_np
        f_b = factor_np.astype(np.float16).reshape(1, 3, 1, 1)
        v_b = value_np.astype(np.float16).reshape(1, 3, 1, 1)
        expected_np = np.add(np.multiply(img_np, f_b, dtype=np.float16), v_b, dtype=np.float16)
    else:
        factor_np = rng.uniform(0.5, 1.5, (2, 3, 16, 20)).astype(np.float16)
        value_np = rng.uniform(-0.5, 0.5, (2, 3, 16, 20)).astype(np.float16)
        factor = torch.from_numpy(factor_np.copy())
        value = torch.from_numpy(value_np.copy())
        expected_np = np.add(np.multiply(img_np, factor_np, dtype=np.float16), value_np, dtype=np.float16)

    out = torch.empty_like(img) if output_mode == "out_separate" else img if output_mode == "out_img" else None
    result = multiply_add(img, factor, value, layout="NCHW", out=out)

    if out is not None:
        assert result is out
    else:
        assert result is not img
        np.testing.assert_array_equal(img.numpy(), img_np)
    np.testing.assert_array_equal(result.numpy(), expected_np)


def test_multiply_add_float16_torch_negative_stride_out() -> None:
    from albucore.torch_backend import multiply_add_float16_torch

    rng = np.random.default_rng(3510)
    img = rng.uniform(-1.0, 1.0, (32, 48, 3)).astype(np.float16)
    factor = np.array([0.5, 1.25, 1.5], dtype=np.float32)
    value = np.array([-0.5, 0.25, 0.75], dtype=np.float32)
    out_backing = np.empty((32, 48, 3), dtype=np.float16)
    out = out_backing[:, ::-1, :]

    result = multiply_add_float16_torch(img, factor, value, minimum_elements=1, out=out)
    assert result is out
    expected = np.add(
        np.multiply(img, factor.astype(np.float16), dtype=np.float16),
        value.astype(np.float16),
        dtype=np.float16,
    )
    np.testing.assert_array_equal(result, expected)


def test_multiply_add_uint8_shared_domain_all_levels() -> None:
    from albucore.arithmetic import _UINT8_DOMAIN_FLOAT32, _UINT8_DOMAIN_FLOAT32_COL

    assert not _UINT8_DOMAIN_FLOAT32.flags.writeable
    assert not _UINT8_DOMAIN_FLOAT32_COL.flags.writeable
    domain_before = _UINT8_DOMAIN_FLOAT32.copy()

    levels = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    img = np.repeat(levels, 3, axis=2)

    scalar_out = multiply_add(img, 1.25, 4.7)
    expected_scalar = np.clip(img.astype(np.float32) * 1.25 + 4.7, 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(scalar_out, expected_scalar)

    factor_vec = np.array([0.5, 1.25, 2.0], dtype=np.float32)
    value_vec = np.array([-10.2, 4.7, 30.9], dtype=np.float32)
    vector_out = multiply_add(img, factor_vec, value_vec)
    expected_vector = np.clip(img.astype(np.float32) * factor_vec + value_vec, 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(vector_out, expected_vector)

    np.testing.assert_array_equal(_UINT8_DOMAIN_FLOAT32, domain_before)


@pytest.mark.parametrize(("shape", "layout"), [((2, 3, 12, 16), "NCHW"), ((2, 9, 12, 16), "NCHW"), ((2, 3, 4, 6, 8), "NCDHW")])
@pytest.mark.parametrize("output_mode", ["allocate", "out_separate", "out_img"])
def test_multiply_add_uint8_tensor_batch_channel_vectors(shape: tuple[int, ...], layout: str, output_mode: str) -> None:
    import torch

    rng = np.random.default_rng(328)
    channels = shape[1]
    img_np = rng.integers(0, 256, size=shape, dtype=np.uint8)
    factor = np.linspace(0.5, 1.5, channels, dtype=np.float32)
    value = np.arange(channels, dtype=np.float32) - 1.0
    img = torch.from_numpy(img_np.copy()).contiguous()

    f_b = factor.reshape(1, channels, *([1] * (len(shape) - 2)))
    v_b = value.reshape(1, channels, *([1] * (len(shape) - 2)))
    expected = np.clip(img_np.astype(np.float32) * f_b + v_b, 0, 255).astype(np.uint8)

    out = torch.empty_like(img) if output_mode == "out_separate" else img if output_mode == "out_img" else None
    result = multiply_add(img, factor, value, layout=layout, out=out)  # type: ignore[arg-type]

    if out is not None:
        assert result is out
    else:
        assert result is not img
        assert result.is_contiguous()
        np.testing.assert_array_equal(img.numpy(), img_np)
    np.testing.assert_array_equal(result.numpy(), expected)
