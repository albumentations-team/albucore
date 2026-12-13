"""``apply_uint8_lut``: reference equality, volumes, errors, routing, arithmetic parity."""

from __future__ import annotations

from itertools import product

import cv2
import numpy as np
import pytest

from albucore import apply_uint8_lut, multiply, multiply_add
from albucore.arithmetic import _apply_lut
from albucore.utils import clip


def _ref_per_channel(img: np.ndarray, luts: np.ndarray) -> np.ndarray:
    c = img.shape[-1]
    return np.stack([luts[:, 0, i][img[..., i]] for i in range(c)], axis=-1)


@pytest.mark.parametrize(
    ("shape", "seed"),
    [
        *product([(17, 19, 1), (32, 24, 3), (8, 16, 5), (4, 8, 9)], (0, 1)),
        *product([(5, 12, 14, 1), (4, 8, 9, 3), (3, 6, 7, 5)], (0, 3)),
        ((512, 512, 5), 16),
        ((640, 640, 2), 16),
        ((128, 128, 3), 16),
    ],
)
def test_apply_uint8_lut_shared_matches_numpy(shape: tuple[int, ...], seed: int) -> None:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    lut = rng.integers(0, 256, size=(256,), dtype=np.uint8)
    out = apply_uint8_lut(img, lut)
    np.testing.assert_array_equal(out, lut[img])


@pytest.mark.parametrize(
    ("shape", "seed"),
    [
        *product([(11, 13, 3), (6, 7, 5), (4, 5, 9)], (0, 2)),
        ((5, 10, 11, 3), 11),
    ],
)
def test_apply_uint8_lut_per_channel_matches_numpy(shape: tuple[int, ...], seed: int) -> None:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    c = shape[-1]
    luts = rng.integers(0, 256, size=(256, 1, c), dtype=np.uint8)
    out = apply_uint8_lut(img, luts)
    np.testing.assert_array_equal(out, _ref_per_channel(img, luts))


def test_apply_shared_large_hwc_matches_cv2() -> None:
    rng = np.random.default_rng(21)
    shape = (512, 512, 5)
    img = np.ascontiguousarray(rng.integers(0, 256, size=shape, dtype=np.uint8))
    lut = rng.integers(0, 256, size=(256,), dtype=np.uint8)
    a = apply_uint8_lut(img.copy(), lut)
    b = cv2.LUT(img, lut)
    np.testing.assert_array_equal(a, b)


def test_multiply_scalar_and_channels_match_float32_reference() -> None:
    rng = np.random.default_rng(4)
    img = rng.integers(0, 256, size=(12, 14, 3), dtype=np.uint8)
    for m in (1.5, np.array([0.5, 1.0, 2.0], dtype=np.float32)):
        np.testing.assert_array_equal(
            multiply(img, m),
            np.clip(img.astype(np.float32) * m, 0, 255).astype(np.uint8),
        )


def test_multiply_add_table_parity_small() -> None:
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, size=(10, 11, 3), dtype=np.uint8)
    np.testing.assert_array_equal(
        multiply_add(img, 1.25, 3),
        np.clip(img.astype(np.float32) * np.float32(1.25) + np.float32(3), 0, 255).astype(np.uint8),
    )


def _ref_multiply_uint8(img: np.ndarray, factor: float) -> np.ndarray:
    return clip(np.multiply(img.astype(np.float32, copy=False), float(factor)), np.uint8)


@pytest.mark.parametrize("shape", [(3, 16, 16, 3)])
@pytest.mark.parametrize("factor", [0.5, 2.0, 1.25])
def test_multiply_scalar_volume_matches_float_reference(shape: tuple[int, ...], factor: float) -> None:
    rng = np.random.default_rng(22)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    got = multiply(img, factor)
    np.testing.assert_array_equal(got, _ref_multiply_uint8(img, factor))


@pytest.mark.parametrize("shape", [(2, 4, 5, 3)])
def test_multiply_vector_volume_matches_float_reference(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(23)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    c = shape[-1]
    vec = np.linspace(0.8, 1.2, num=c, dtype=np.float32)
    got = multiply(img, vec)
    np.testing.assert_array_equal(got, _ref_multiply_uint8_vector(img, vec))


def _ref_multiply_uint8_vector(img: np.ndarray, vec: np.ndarray) -> np.ndarray:
    f = vec.reshape((1,) * (img.ndim - 1) + (img.shape[-1],))
    return clip(np.multiply(img.astype(np.float32, copy=False), f), np.uint8)


@pytest.mark.parametrize("shape", [(2, 5, 6, 3)])
def test_multiply_add_scalar_volume_matches_float_reference(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(24)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    got = multiply_add(img, 1.1, 4.0)
    ref = clip(np.multiply(img.astype(np.float32, copy=False), 1.1) + 4.0, np.uint8)
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("shape", [(2, 5, 6, 3)])
def test_apply_lut_multiply_volume_matches_apply_uint8_lut(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(25)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    factor = 1.3
    lut = np.clip(np.arange(256, dtype=np.float32) * factor, 0, 255).astype(np.uint8)
    a = _apply_lut(img, factor, 'multiply')
    b = apply_uint8_lut(img, lut)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("operation", ["add", "multiply", "power"])
def test_apply_lut_scalar_hwc_matches_apply_uint8_lut(operation: str) -> None:
    rng = np.random.default_rng(26)
    img = rng.integers(0, 256, size=(9, 11, 3), dtype=np.uint8)
    if operation == "add":
        v = 7.0
    elif operation == "multiply":
        v = 1.2
    else:
        v = 1.05
    lut = np.clip(getattr(np, operation)(np.arange(256, dtype=np.float32), v), 0, 255).astype(np.uint8)
    a = _apply_lut(img, v, operation)
    b = apply_uint8_lut(img, lut)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("shape", "layout"),
    [
        ((1, 8, 10), "CHW"),
        ((3, 8, 10), "CHW"),
        ((9, 8, 10), "CHW"),
        ((2, 3, 8, 10), "NCHW"),
        ((2, 9, 8, 10), "NCHW"),
        ((3, 4, 6, 8), "CDHW"),
        ((2, 9, 4, 6, 8), "NCDHW"),
    ],
)
@pytest.mark.parametrize("output_mode", ["allocate", "out_separate", "out_img", "out_strided"])
def test_apply_uint8_lut_planar_tensor_routes(shape: tuple[int, ...], layout: str, output_mode: str) -> None:
    import torch

    rng = np.random.default_rng(344)
    c_axis = 0 if layout in ("CHW", "CDHW") else 1
    channels = shape[c_axis]
    img_np = rng.integers(0, 256, size=shape, dtype=np.uint8)
    lut = rng.integers(0, 256, size=(256, 1, channels), dtype=np.uint8)
    img = torch.from_numpy(img_np.copy()).contiguous()

    expected_np = np.empty_like(img_np)
    for ch in range(channels):
        slc = (ch,) if c_axis == 0 else (slice(None), ch)
        expected_np[slc] = lut[img_np[slc], 0, ch]

    if output_mode == "out_separate":
        out = torch.empty_like(img)
    elif output_mode == "out_img":
        out = img
    elif output_mode == "out_strided":
        out = torch.empty((*shape[:-1], shape[-1] * 2), dtype=torch.uint8)[..., ::2]
    else:
        out = None

    result = apply_uint8_lut(img, lut, out=out, layout=layout)  # type: ignore[arg-type]
    if out is not None:
        assert result is out
    else:
        assert result is not img
        assert result.is_contiguous()
        np.testing.assert_array_equal(img.numpy(), img_np)
    np.testing.assert_array_equal(result.numpy(), expected_np)


@pytest.mark.parametrize("channels", [1, 3, 9])
@pytest.mark.parametrize("lut_kind", ["shared_per_image", "per_channel_per_image"])
@pytest.mark.parametrize("input_layout", ["contiguous", "strided_crop", "readonly"])
@pytest.mark.parametrize("output_mode", ["allocate", "out_separate", "out_img", "out_strided"])
def test_apply_uint8_lut_per_image_numpy_batch(
    channels: int,
    lut_kind: str,
    input_layout: str,
    output_mode: str,
) -> None:
    if input_layout == "readonly" and output_mode == "out_img":
        pytest.skip("Cannot alias readonly input as out")

    rng = np.random.default_rng(325)
    batch_size = 3
    base = rng.integers(0, 256, size=(batch_size, 16, 20, channels), dtype=np.uint8)
    if input_layout == "strided_crop":
        img = base[:, 2:14:2, 3:17:2, :]
    elif input_layout == "readonly":
        img = base.copy()
        img.flags.writeable = False
    else:
        img = base
    img_snapshot = img.copy()

    if lut_kind == "shared_per_image":
        lut = rng.integers(0, 256, size=(batch_size, 256), dtype=np.uint8)
        expected = np.stack([lut[i, img_snapshot[i]] for i in range(batch_size)], axis=0)
    else:
        lut = rng.integers(0, 256, size=(batch_size, 256, 1, channels), dtype=np.uint8)
        expected = np.empty_like(img_snapshot)
        for i in range(batch_size):
            for ch in range(channels):
                expected[i, ..., ch] = lut[i, img_snapshot[i, ..., ch], 0, ch]

    if output_mode == "out_separate":
        out = np.empty_like(img_snapshot)
    elif output_mode == "out_img":
        out = img
    elif output_mode == "out_strided":
        out = np.empty((*img_snapshot.shape[:-1], channels * 2), dtype=np.uint8)[..., ::2]
    else:
        out = None

    result = apply_uint8_lut(img, lut, out=out)
    if out is not None:
        assert result is out
    else:
        assert result is not img
        assert result.flags.writeable
        np.testing.assert_array_equal(img, img_snapshot)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("shape", "layout"),
    [
        ((3, 1, 8, 10), "NCHW"),
        ((3, 3, 8, 10), "NCHW"),
        ((2, 9, 8, 10), "NCHW"),
        ((2, 3, 4, 6, 8), "NCDHW"),
    ],
)
@pytest.mark.parametrize("lut_kind", ["shared_per_image", "per_channel_per_image"])
@pytest.mark.parametrize("input_layout", ["contiguous", "strided_crop"])
@pytest.mark.parametrize("output_mode", ["allocate", "out_separate", "out_img", "out_strided"])
def test_apply_uint8_lut_per_image_tensor_batch(
    shape: tuple[int, ...],
    layout: str,
    lut_kind: str,
    input_layout: str,
    output_mode: str,
) -> None:
    import torch

    rng = np.random.default_rng(3250)
    batch_size, channels = shape[0], shape[1]
    base_np = rng.integers(0, 256, size=(*shape[:-1], shape[-1] * 2), dtype=np.uint8)
    base_t = torch.from_numpy(base_np)
    img = base_t[..., ::2] if input_layout == "strided_crop" else base_t[..., : shape[-1]].contiguous()
    img_snapshot = img.numpy().copy()

    if lut_kind == "shared_per_image":
        lut = rng.integers(0, 256, size=(batch_size, 256), dtype=np.uint8)
        expected = np.stack([lut[i, img_snapshot[i]] for i in range(batch_size)], axis=0)
    else:
        lut = rng.integers(0, 256, size=(batch_size, 256, 1, channels), dtype=np.uint8)
        expected = np.empty_like(img_snapshot)
        for i in range(batch_size):
            for ch in range(channels):
                expected[i, ch] = lut[i, img_snapshot[i, ch], 0, ch]

    if output_mode == "out_separate":
        out = torch.empty_like(img)
    elif output_mode == "out_img":
        out = img
    elif output_mode == "out_strided":
        out = torch.empty((*shape[:-1], shape[-1] * 2), dtype=torch.uint8)[..., ::2]
    else:
        out = None

    result = apply_uint8_lut(img, lut, out=out, layout=layout)  # type: ignore[arg-type]
    if out is not None:
        assert result is out
    else:
        assert result is not img
        np.testing.assert_array_equal(img.numpy(), img_snapshot)
    np.testing.assert_array_equal(result.numpy(), expected)
