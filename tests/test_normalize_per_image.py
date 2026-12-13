import numpy as np
import pytest
import torch

from albucore import normalize_per_image

MODES = ("image", "image_per_channel", "min_max", "min_max_per_channel")


@pytest.mark.parametrize("mode", ["image", "image_per_channel"])
@pytest.mark.parametrize("shape", [(600, 1000, 1), (600, 500, 4), (600, 500, 5), (2, 300, 500, 5)])
def test_adaptive_large_uint8_moments_do_not_overflow(shape, mode):
    image = np.random.default_rng(137).integers(240, 256, shape, dtype=np.uint8)
    wide = image.astype(np.float64)
    axes = None if mode == "image" else tuple(range(image.ndim - 1))
    expected = (wide - wide.mean(axis=axes)) / (wide.std(axis=axes) + 1e-4)

    result = normalize_per_image(image, mode)

    assert result.shape == image.shape
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("channels", [1, 2])
def test_adaptive_small_values(dtype, mode, channels):
    image = np.arange(1, 4 * channels + 1, dtype=dtype).reshape(2, 2, channels)
    wide = image.astype(np.float64)
    axes = (0, 1) if mode.endswith("per_channel") else None
    if mode in ("image", "image_per_channel"):
        expected = (wide - wide.mean(axis=axes)) / (wide.std(axis=axes) + 1e-4)
    else:
        epsilon = 1e-4 if mode == "min_max_per_channel" and (dtype == np.uint8 or channels > 1) else 0
        expected = (wide - wide.min(axis=axes)) / (wide.max(axis=axes) - wide.min(axis=axes) + epsilon)

    result = normalize_per_image(image, mode)

    assert result.shape == image.shape
    assert result.dtype == (np.float16 if dtype == np.float16 else np.float32)
    if dtype == np.float16:
        np.testing.assert_array_max_ulp(result, expected.astype(np.float16), maxulp=1)
    else:
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("mode", ["image_per_channel", "min_max_per_channel"])
@pytest.mark.parametrize("shape", [(17, 19, 9), (2, 5, 7, 9)])
def test_adaptive_uint8_many_channels(shape, mode):
    image = np.random.default_rng(137).integers(0, 256, size=shape, dtype=np.uint8)
    wide = image.astype(np.float64)
    axes = tuple(range(image.ndim - 1))
    if mode == "image_per_channel":
        expected = (wide - wide.mean(axis=axes)) / (wide.std(axis=axes) + 1e-4)
    else:
        expected = (wide - wide.min(axis=axes)) / (wide.max(axis=axes) - wide.min(axis=axes) + 1e-4)

    result = normalize_per_image(image, mode)

    assert result.shape == image.shape
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", [(99, 101, 1), (99, 101, 3), (99, 101, 7)])
def test_adaptive_moments_range_and_source_preservation(dtype, mode, shape):
    rng = np.random.default_rng(137)
    image = (
        rng.integers(0, 256, size=shape, dtype=dtype)
        if dtype == np.uint8
        else (rng.random(shape, dtype=np.float32) * 255).astype(dtype)
    )
    original = image.copy()

    result = normalize_per_image(image, mode)

    assert result.shape == shape
    assert result.dtype == (np.float16 if dtype == np.float16 else np.float32)
    np.testing.assert_array_equal(image, original)
    wide_result = result.astype(np.float64)
    if mode.startswith("min_max"):
        assert abs(wide_result.min()) < 1e-6
        assert abs(wide_result.max() - 1) < 1e-6
    else:
        axes = tuple(range(image.ndim - 1)) if mode.endswith("per_channel") else None
        np.testing.assert_allclose(wide_result.mean(axis=axes), 0, atol=1e-3)
        np.testing.assert_allclose(wide_result.std(axis=axes), 1, atol=1e-3)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("channels", [1, 3, 7])
def test_adaptive_constant_channels(dtype, mode, channels):
    image = np.full((99, 101, channels), 1 if dtype == np.uint8 else 0.5, dtype=dtype)

    result = normalize_per_image(image, mode)

    np.testing.assert_array_equal(result, np.zeros_like(image, dtype=np.float16 if dtype == np.float16 else np.float32))


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("mode", MODES)
def test_adaptive_repeated_images_preserve_statistics(dtype, mode):
    rng = np.random.default_rng(137)
    image = (
        rng.integers(0, 256, size=(64, 80, 3), dtype=dtype)
        if dtype == np.uint8
        else rng.standard_normal((64, 80, 3)).astype(dtype)
    )
    batch = np.stack([image] * 4)

    single = normalize_per_image(image, mode)
    result = normalize_per_image(batch, mode)

    assert result.shape == batch.shape
    for item in result:
        if dtype == np.float16:
            np.testing.assert_array_max_ulp(item, single, maxulp=1)
        else:
            tolerance = 1e-3 if mode == "image_per_channel" else 1e-5
            np.testing.assert_allclose(item, single, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("output_mode", ["allocate", "output", "alias"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("normalization", ["image", "image_per_channel", "min_max", "min_max_per_channel"])
@pytest.mark.parametrize("shape", [(11, 13, 1), (11, 13, 3), (11, 13, 9), (2, 5, 11, 13, 3)])
@pytest.mark.parametrize("strided", [False, True])
def test_normalize_non_native_byte_order(output_mode, dtype, normalization, shape, strided):
    native = np.linspace(0.125, 0.875, num=np.prod(shape), dtype=dtype).reshape(shape)
    foreign = native.astype(np.dtype(dtype).newbyteorder("S"))
    if strided:
        native = native[..., ::2, :]
        foreign = foreign[..., ::2, :]
    if output_mode != "alias":
        foreign.setflags(write=False)
    source_bytes = foreign.tobytes()
    expected = normalize_per_image(native, normalization)
    output = foreign if output_mode == "alias" else np.empty_like(foreign) if output_mode == "output" else None

    result = normalize_per_image(foreign, normalization, out=output)

    assert result.shape == foreign.shape
    assert result.dtype == foreign.dtype
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result, expected)
    if output is not None:
        assert result is output
    if output_mode != "alias":
        assert foreign.tobytes() == source_bytes
        assert not np.shares_memory(result, foreign)


@pytest.mark.parametrize("normalization", ["min_max", "min_max_per_channel"])
@pytest.mark.parametrize(("shape", "layout"), [((4, 3, 12, 16), "NCHW"), ((2, 3, 4, 12, 16), "NCDHW")])
@pytest.mark.parametrize("output_mode", ["allocate", "output", "alias"])
def test_adaptive_tensor_batch_minmax_edge_cases(normalization, shape, layout, output_mode):
    rng = np.random.default_rng(365)
    base = rng.uniform(-1.0, 1.0, shape).astype(np.float32)
    base[0] = 0.0
    base[0, 0] = -0.0
    base[1, 0] = 3.25
    if shape[0] > 2:
        base[2] = 1.0 + rng.uniform(0.0, 1e-7, shape[1:]).astype(np.float32)
    tensor = torch.from_numpy(base).contiguous()
    before = tensor.clone()
    destination = tensor if output_mode == "alias" else torch.empty_like(tensor) if output_mode == "output" else None

    expected = torch.stack(
        [
            torch.from_numpy(
                normalize_per_image(np.moveaxis(item.numpy(), 0, -1), normalization),
            ).movedim(-1, 0)
            for item in before
        ],
    )

    result = normalize_per_image(tensor, normalization, out=destination, layout=layout)

    assert result.shape == shape
    assert result.dtype == torch.float32
    if destination is not None:
        assert result is destination
    if output_mode != "alias":
        torch.testing.assert_close(tensor, before, rtol=0, atol=0)
    np.testing.assert_allclose(result.numpy(), expected.numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(result[0].numpy(), 0.0)
    assert not np.signbit(result[0, 0].numpy()).any()


@pytest.mark.parametrize("shape", [(48, 64, 3), (2, 16, 20, 3), (8, 12, 16, 17)])
@pytest.mark.parametrize("storage", ["contiguous", "readonly", "strided", "out_contiguous", "out_strided"])
def test_uint8_min_max_per_channel_edge_cases(shape: tuple[int, ...], storage: str) -> None:
    rng = np.random.default_rng(331)
    base = rng.integers(0, 256, shape, dtype=np.uint8)
    base[..., 0] = 42  # constant channel
    base[0, 0, -1] = 0
    base[-1, -1, -1] = 255
    image = base[:, ::2] if storage == "strided" else base.copy()
    if storage == "readonly":
        image.flags.writeable = False
    before = image.copy()

    axes = tuple(range(image.ndim - 1))
    lower = np.min(image, axis=axes, keepdims=True).astype(np.float32)
    upper = np.max(image, axis=axes, keepdims=True).astype(np.float32)
    expected = np.clip((image.astype(np.float32) - lower) / (upper - lower + 1e-4), 0.0, 1.0)

    backing = None
    out = None
    if storage == "out_contiguous":
        out = np.empty(image.shape, dtype=np.float32)
    elif storage == "out_strided":
        backing = np.full((*image.shape[:-1], image.shape[-1] * 2), 137.0, dtype=np.float32)
        out = backing[..., ::2]

    result = normalize_per_image(image, "min_max_per_channel", out=out)

    assert result.dtype == np.float32
    assert result.shape == image.shape
    if out is not None:
        assert result is out
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(image, before)
    if backing is not None:
        np.testing.assert_array_equal(backing[..., 1::2], 137.0)


def test_normalize_per_image_constant_float32_exact_zero() -> None:
    image = np.full((128, 160, 3), 0.3, dtype=np.float32)

    result = normalize_per_image(image, "image_per_channel")

    np.testing.assert_array_equal(result, 0.0)


@pytest.mark.parametrize("shape", [(4, 16, 20, 3), (16, 20, 9)])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("out_mode", ["allocate", "out_separate", "out_alias", "strided_in"])
def test_normalize_per_image_batch_and_many_channel_centered_parity(
    shape: tuple[int, ...],
    dtype: type[np.floating],
    out_mode: str,
) -> None:
    rng = np.random.default_rng(321)
    base = rng.uniform(0.0, 1.0, size=shape).astype(dtype)
    image = base[..., ::2, :] if out_mode == "strided_in" else base
    before = image.copy()
    out = image if out_mode == "out_alias" else np.empty_like(image) if out_mode == "out_separate" else None

    result = normalize_per_image(image, "image_per_channel", out=out)

    axes = tuple(range(image.ndim - 1))
    mean = before.astype(np.float64).mean(axis=axes, keepdims=True)
    std = before.astype(np.float64).std(axis=axes, keepdims=True) + 1e-4
    expected = np.clip((before.astype(np.float64) - mean) / std, -20.0, 20.0).astype(dtype)
    if out is not None:
        assert result is out
    assert result.dtype == dtype
    atol = 2e-3 if dtype is np.float16 else 1e-5
    np.testing.assert_allclose(result, expected, rtol=atol, atol=atol)
