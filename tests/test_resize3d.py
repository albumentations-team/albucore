# ruff: noqa: S101
"""Contract and differential tests for public DHWC/CPU-CDHW ``resize3d``."""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as torch_f

from albucore import resize3d
from albucore.geometric import _can_resize3d_joint_hw, _resize3d_numpy_axis_packing, _resize3d_numpy_joint_hw
from albucore.utils import get_opencv_max_channels


def _numpy_volume(dtype: type[np.uint8 | np.float32], channels: int) -> np.ndarray:
    """Create a reproducible DHWC volume with the requested supported dtype."""
    rng = np.random.default_rng(20260803)
    shape = (5, 7, 9, channels)
    if dtype is np.uint8:
        return rng.integers(0, 256, size=shape, dtype=np.uint8)
    return rng.random(shape, dtype=np.float32)


def _torch_linear_reference(volume: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """Float32-accumulated linear reference for uint8, float16, and float32 Tensor inputs."""
    working = volume if volume.dtype == torch.float32 else volume.to(torch.float32)
    with torch.inference_mode():
        result = torch_f.interpolate(working.unsqueeze(0), size=size, mode="trilinear", align_corners=False)
        if volume.dtype == torch.uint8:
            result = torch.minimum(result + 0.5, result.new_tensor(255)).to(torch.uint8)
        elif volume.dtype == torch.float16:
            result = result.to(torch.float16)
    return cast("torch.Tensor", result.squeeze(0))


@pytest.mark.parametrize("dtype", [np.uint8, np.float32], ids=["uint8", "float32"])
@pytest.mark.parametrize("channels", [1, 3, 5], ids=["c1", "c3", "c5"])
@pytest.mark.parametrize("size", [(3, 5, 12), (8, 11, 4)], ids=["mixed", "up_down"])
@pytest.mark.parametrize("interpolation", [cv2.INTER_NEAREST, cv2.INTER_LINEAR], ids=["nearest", "linear"])
def test_resize3d_numpy_preserves_public_contract(
    dtype: type[np.uint8 | np.float32],
    channels: int,
    size: tuple[int, int, int],
    interpolation: int,
) -> None:
    volume = _numpy_volume(dtype, channels)

    result = resize3d(volume, size, interpolation=interpolation)

    assert isinstance(result, np.ndarray)
    assert result.shape == (*size, channels)
    assert result.dtype == volume.dtype
    if interpolation == cv2.INTER_NEAREST:
        expected = _resize3d_numpy_axis_packing(volume, size, interpolation, antialias=False)
        np.testing.assert_array_equal(result, expected)
    elif dtype is np.float32:
        expected = _resize3d_numpy_axis_packing(volume, size, interpolation, antialias=False)
        np.testing.assert_allclose(result, expected, rtol=2e-5, atol=2e-5)
    else:
        assert result.min() >= 0
        assert result.max() <= 255


def test_resize3d_numpy_antialias_mixed_axes_uses_three_pass_semantics() -> None:
    """Mixed H/W scale directions retain per-axis antialias behaviour through the safe fallback."""
    volume = _numpy_volume(np.float32, channels=5)
    size = (3, 4, 12)

    result = resize3d(volume, size, interpolation=cv2.INTER_LINEAR, antialias=True)
    expected = _resize3d_numpy_axis_packing(volume, size, cv2.INTER_LINEAR, antialias=True)

    np.testing.assert_allclose(result, expected, rtol=0, atol=0)


def test_resize3d_numpy_falls_back_when_joint_hw_packing_exceeds_opencv_limit() -> None:
    """A small high-channel DHWC volume never asks OpenCV to encode more than its supported channel count."""
    depth = 3
    channels = get_opencv_max_channels() // depth + 1
    volume = np.arange(depth * 5 * 7 * channels, dtype=np.uint8).reshape(depth, 5, 7, channels)
    size = (4, 8, 11)

    assert not _can_resize3d_joint_hw(volume, size, antialias=False)
    result = resize3d(volume, size, interpolation=cv2.INTER_NEAREST)
    expected = _resize3d_numpy_axis_packing(volume, size, cv2.INTER_NEAREST, antialias=False)

    np.testing.assert_array_equal(result, expected)


def test_resize3d_numpy_accepts_noncontiguous_dhwc() -> None:
    volume = _numpy_volume(np.float32, channels=5)[:, :, ::2, :]

    result = resize3d(volume, (4, 6, 8))

    assert result.shape == (4, 6, 8, 5)
    assert result.dtype == np.float32


def test_resize3d_numpy_identity_returns_input() -> None:
    volume = _numpy_volume(np.uint8, channels=3)

    assert resize3d(volume, volume.shape[:3]) is volume


@pytest.mark.parametrize("dtype", [np.uint8, np.float32], ids=["uint8", "float32"])
@pytest.mark.parametrize(
    "shape",
    [(1, 128, 160, 1), (8, 64, 96, 3), (64, 64, 80, 9), (512, 128, 128, 1), (513, 128, 128, 1)],
)
@pytest.mark.parametrize("layout", ["contiguous", "positive_stride", "negative_stride", "readonly"])
@pytest.mark.parametrize("interpolation", [cv2.INTER_NEAREST, cv2.INTER_LINEAR], ids=["nearest", "linear"])
def test_resize3d_numpy_xy_downscale_preserves_independent_depth_slices(
    dtype: type[np.uint8 | np.float32],
    shape: tuple[int, int, int, int],
    layout: str,
    interpolation: int,
) -> None:
    rng = np.random.default_rng(137)
    if dtype is np.uint8:
        volume = rng.integers(0, 256, size=shape, dtype=np.uint8)
    else:
        volume = rng.random(shape, dtype=np.float32)
    if layout == "positive_stride":
        volume = np.repeat(volume, 2, axis=2)[:, :, ::2]
    elif layout == "negative_stride":
        volume = volume[:, :, ::-1]
    elif layout == "readonly":
        volume.flags.writeable = False
    before = volume.copy()
    size = (shape[0], shape[1] // 2, shape[2] // 2)

    result = resize3d(volume, size, interpolation=interpolation)

    assert result.shape == (*size, shape[-1])
    assert result.dtype == volume.dtype
    assert not np.shares_memory(result, volume)
    np.testing.assert_array_equal(volume, before)
    if interpolation == cv2.INTER_NEAREST:
        rows = np.arange(size[1]) * shape[1] // size[1]
        columns = np.arange(size[2]) * shape[2] // size[2]
        expected = before[:, rows[:, None], columns[None, :], :]
        np.testing.assert_array_equal(result, expected)
    elif dtype is np.float32:
        tensor = torch.from_numpy(before).permute(3, 0, 1, 2)
        expected = _torch_linear_reference(tensor, size).permute(1, 2, 3, 0).numpy()
        np.testing.assert_allclose(result, expected, rtol=2e-5, atol=2e-5)
    else:
        expected = np.stack(
            [np.atleast_3d(cv2.resize(image, (size[2], size[1]), interpolation=interpolation)) for image in before],
        )
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32], ids=["uint8", "float32"])
@pytest.mark.parametrize("channels", [1, 5, 9])
def test_resize3d_numpy_xy_antialias_matches_block_averages(
    dtype: type[np.uint8 | np.float32],
    channels: int,
) -> None:
    rng = np.random.default_rng(137)
    shape = (8, 128, 160, channels)
    if dtype is np.uint8:
        volume = rng.integers(0, 256, size=shape, dtype=np.uint8)
    else:
        volume = rng.random(shape, dtype=np.float32)
    before = volume.copy()

    result = resize3d(volume, (8, 32, 40), antialias=True)
    expected = before.astype(np.float32).reshape(8, 32, 4, 40, 4, channels).mean(axis=(2, 4))

    assert result.dtype == volume.dtype
    assert not np.shares_memory(result, volume)
    np.testing.assert_array_equal(volume, before)
    if dtype is np.float32:
        np.testing.assert_allclose(result, expected, rtol=2e-6, atol=2e-6)
    else:
        delta = np.abs(result.astype(np.int16) - np.floor(expected + 0.5).astype(np.int16))
        assert delta.max() <= 1


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("width", [127, 128, 129])
def test_resize3d_xy_plane_routing_boundary_preserves_linear_results(
    dtype: type[np.uint8 | np.float32], width: int,
) -> None:
    rng = np.random.default_rng(137)
    shape = (8, 128, width, 1)
    volume = rng.integers(0, 256, shape, dtype=np.uint8) if dtype is np.uint8 else rng.random(shape, dtype=np.float32)
    size = (8, 64, width // 2)
    expected = _resize3d_numpy_joint_hw(volume, size, cv2.INTER_LINEAR, antialias=False)

    result = resize3d(volume, size)

    if dtype is np.float32:
        np.testing.assert_allclose(result, expected, rtol=2e-5, atol=2e-5)
    else:
        difference = np.abs(result.astype(np.int16) - expected.astype(np.int16))
        assert difference.max() <= 1


@pytest.mark.parametrize("channels", [1, 3])
def test_resize3d_fractional_uint8_xy_scale_keeps_existing_rounding(channels: int) -> None:
    volume = np.random.default_rng(137).integers(0, 256, (4, 128, 160, channels), dtype=np.uint8)
    size = (4, 65, 81)
    expected = _resize3d_numpy_joint_hw(volume, size, cv2.INTER_LINEAR, antialias=False)

    result = resize3d(volume, size)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32], ids=["uint8", "float32"])
@pytest.mark.parametrize("source_shape", [(1, 7, 9), (5, 1, 9), (5, 7, 1)], ids=["unit_d", "unit_h", "unit_w"])
def test_resize3d_numpy_accepts_every_unit_input_axis(
    dtype: type[np.uint8 | np.float32],
    source_shape: tuple[int, int, int],
) -> None:
    rng = np.random.default_rng(20260803)
    shape = (*source_shape, 5)
    volume: np.ndarray
    if dtype is np.uint8:
        volume = rng.integers(0, 256, size=shape, dtype=np.uint8)
    else:
        volume = rng.random(shape, dtype=np.float32)

    result = resize3d(volume, (4, 6, 8))

    assert result.shape == (4, 6, 8, 5)
    assert result.dtype == volume.dtype
    assert not np.shares_memory(result, volume)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32], ids=["uint8", "float32"])
def test_resize3d_numpy_depth_unit_linear_preserves_dtype(dtype: type[np.uint8 | np.float32]) -> None:
    """The measured D-to-one NumPy route keeps float32 intermediates and the public dtype."""
    volume = _numpy_volume(dtype, channels=5)

    result = resize3d(volume, (1, 6, 8))

    assert result.shape == (1, 6, 8, 5)
    assert result.dtype == volume.dtype


@pytest.mark.parametrize("layout", ["strided", "negative_stride", "strided_channels"])
def test_resize3d_numpy_float16_depth_unit_accepts_noncontiguous_input(layout: str) -> None:
    volume = np.random.default_rng(20260803).random((8, 32, 64, 3), dtype=np.float32).astype(np.float16)
    if layout == "strided":
        volume = volume[:, :, ::2]
    elif layout == "negative_stride":
        volume = volume[:, :, ::-1]
    else:
        volume = volume[..., ::2]
    source = volume.copy()
    expected = resize3d(volume.copy(order="C"), (1, 16, 16))

    result = resize3d(volume, (1, 16, 16))

    assert result.shape == (1, 16, 16, volume.shape[-1])
    assert result.dtype == np.float16
    assert not np.shares_memory(result, volume)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(volume, source)


def test_resize3d_numpy_uint8_depth_unit_matches_torch_full_route() -> None:
    """The measured uint8 D-to-one route may use the pre-imported CPU Torch kernel without a dtype change."""
    volume = _numpy_volume(np.uint8, channels=5)
    size = (1, 6, 8)

    result = resize3d(volume, size)
    expected = _torch_linear_reference(torch.from_numpy(volume).permute(3, 0, 1, 2), size)

    np.testing.assert_array_equal(result, expected.permute(1, 2, 3, 0).numpy())


@pytest.mark.parametrize("layout", ["readonly", "negative_stride"])
def test_resize3d_numpy_uint8_depth_unit_fallback_preserves_dtype(layout: str) -> None:
    volume = _numpy_volume(np.uint8, channels=5)
    if layout == "readonly":
        volume.flags.writeable = False
    else:
        volume = volume[:, :, ::-1]
    expected = resize3d(volume.copy(order="C"), (1, 6, 8))

    result = resize3d(volume, (1, 6, 8))

    assert result.dtype == np.uint8
    delta = np.abs(result.astype(np.int16) - expected.astype(np.int16))
    assert int(delta.max()) <= 1


def test_resize3d_numpy_float32_downscale_matches_torch_full_route() -> None:
    """The float32 all-downscale route shares NumPy storage with CPU Torch and keeps DHWC output layout."""
    volume = np.random.default_rng(20260803).random((8, 64, 80, 3), dtype=np.float32)
    size = (4, 48, 60)

    result = resize3d(volume, size)
    expected = _torch_linear_reference(torch.from_numpy(volume).permute(3, 0, 1, 2), size)

    np.testing.assert_allclose(result, expected.permute(1, 2, 3, 0).numpy(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32], ids=["uint8", "float32"])
@pytest.mark.parametrize("size", [(1, 4, 5), (3, 1, 5), (3, 4, 1)], ids=["unit_d", "unit_h", "unit_w"])
def test_resize3d_cross_container_unit_output_contract(
    dtype: type[np.uint8 | np.float32],
    size: tuple[int, int, int],
) -> None:
    volume = _numpy_volume(dtype, channels=3)
    tensor = torch.from_numpy(volume).permute(3, 0, 1, 2)

    numpy_result = resize3d(volume, size)
    tensor_result = resize3d(tensor, size).permute(1, 2, 3, 0).numpy()

    assert numpy_result.shape == tensor_result.shape == (*size, 3)
    assert numpy_result.dtype == tensor_result.dtype == volume.dtype
    if dtype is np.float32:
        np.testing.assert_allclose(numpy_result, tensor_result, rtol=2e-5, atol=2e-5)
    else:
        delta = np.abs(numpy_result.astype(np.int16) - tensor_result.astype(np.int16))
        assert delta.max() <= 1


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32], ids=["uint8", "float16", "float32"])
@pytest.mark.parametrize("channels", [1, 5], ids=["c1", "c5"])
@pytest.mark.parametrize("size", [(3, 5, 12), (8, 11, 4)], ids=["mixed", "up_down"])
def test_resize3d_torch_linear_matches_native_cpu_interpolate_outside_all_axis_upscales(
    dtype: torch.dtype,
    channels: int,
    size: tuple[int, int, int],
) -> None:
    if dtype == torch.uint8:
        volume = torch.arange(channels * 5 * 7 * 9, dtype=dtype).reshape(channels, 5, 7, 9)
    else:
        volume = torch.rand((channels, 5, 7, 9), dtype=dtype)

    result = resize3d(volume, size)
    expected = _torch_linear_reference(volume, size)

    assert isinstance(result, torch.Tensor)
    assert result.shape == (channels, *size)
    assert result.dtype == dtype
    if dtype == torch.float16:
        torch.testing.assert_close(result, expected, rtol=0, atol=float(np.finfo(np.float16).eps / 2))
    else:
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32], ids=["uint8", "float16", "float32"])
@pytest.mark.parametrize("channels", [1, 5], ids=["c1", "c5"])
@pytest.mark.parametrize("channel_last_strided", [False, True], ids=["contiguous", "channel_last_strided"])
def test_resize3d_torch_all_axis_upscale_uses_the_fast_numpy_route(
    dtype: torch.dtype,
    channels: int,
    channel_last_strided: bool,
) -> None:
    """At-threshold large all-axis Tensor upscales use the selected route without boundary copies."""
    rng = np.random.default_rng(20260803)
    volume: np.ndarray
    if dtype == torch.uint8:
        volume = rng.integers(0, 256, size=(5, 20, 20, channels), dtype=np.uint8)
    elif dtype == torch.float16:
        volume = rng.random((5, 20, 20, channels), dtype=np.float32).astype(np.float16)
    else:
        volume = rng.random((5, 20, 20, channels), dtype=np.float32)
    tensor = torch.from_numpy(volume).permute(3, 0, 1, 2).contiguous()
    if channel_last_strided:
        tensor = tensor.permute(1, 2, 3, 0).contiguous().permute(3, 0, 1, 2)
    size = (10, 25, 40)

    result = resize3d(tensor, size)
    expected = torch.from_numpy(resize3d(volume, size)).permute(3, 0, 1, 2)
    native = _torch_linear_reference(tensor, size)

    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    if dtype == torch.float32:
        torch.testing.assert_close(result, native, rtol=2e-4, atol=3e-5)
    elif dtype == torch.float16:
        torch.testing.assert_close(result, native, rtol=0, atol=float(np.finfo(np.float16).eps / 2))
    else:
        delta = (result.to(torch.int16) - native.to(torch.int16)).abs()
        assert int(delta.max()) <= 1


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32], ids=["uint8", "float16", "float32"])
def test_resize3d_torch_small_all_axis_upscale_matches_native_cpu_interpolate(dtype: torch.dtype) -> None:
    """Small single-channel uint8 upscales stay native and exact; float inputs use the bridge within its bound."""
    if dtype == torch.uint8:
        volume = torch.arange(5 * 7 * 9, dtype=dtype).reshape(1, 5, 7, 9)
    else:
        volume = torch.rand((1, 5, 7, 9), dtype=dtype)
    size = (8, 11, 13)

    result = resize3d(volume, size)
    expected = _torch_linear_reference(volume, size)

    if dtype == torch.float16:
        torch.testing.assert_close(result, expected, rtol=0, atol=float(np.finfo(np.float16).eps / 2))
    elif dtype == torch.float32:
        torch.testing.assert_close(result, expected, rtol=2e-4, atol=3e-5)
    else:
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32], ids=["uint8", "float16", "float32"])
def test_resize3d_torch_nearest_matches_native_cpu_interpolate(dtype: torch.dtype) -> None:
    """CPU CDHW nearest interpolation does not need a float conversion for either supported dtype."""
    if dtype == torch.uint8:
        volume = torch.arange(3 * 5 * 7 * 9, dtype=dtype).reshape(3, 5, 7, 9)
    else:
        volume = torch.rand((3, 5, 7, 9), dtype=dtype)
    size = (3, 5, 12)

    result = resize3d(volume, size, interpolation=cv2.INTER_NEAREST)
    expected = torch_f.interpolate(volume.unsqueeze(0), size=size, mode="nearest").squeeze(0)

    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_resize3d_torch_noncontiguous_and_identity_contract() -> None:
    volume = torch.rand((5, 5, 7, 9), dtype=torch.float32)[:, :, :, ::2]

    result = resize3d(volume, (4, 6, 8))

    assert result.shape == (5, 4, 6, 8)
    identity_size = (volume.shape[1], volume.shape[2], volume.shape[3])
    assert resize3d(volume, identity_size) is volume


@pytest.mark.parametrize("channels", [1, 3, 9, 520])
@pytest.mark.parametrize("size", [(8, 6, 10), (12, 6, 10)])
@pytest.mark.parametrize("layout", ["contiguous", "strided_spatial", "strided_channel", "readonly"])
def test_resize3d_float16_nearest_preserves_bits_outside_gather_route(
    channels: int,
    size: tuple[int, int, int],
    layout: str,
) -> None:
    special = np.array([-0.0, 0.0, 6e-8, -6e-8, np.inf, -np.inf, 1.5, -2.5], dtype=np.float16)
    base_channels = channels * 2 if layout == "strided_channel" else channels
    base = np.resize(special, (16, 24, 28, base_channels)).astype(np.float16)
    if layout == "strided_spatial":
        volume = base[::2, ::2, ::2, :]
    elif layout == "strided_channel":
        volume = base[:8, :12, :14, ::2]
    elif layout == "readonly":
        volume = base[:8, :12, :14, :]
        volume.flags.writeable = False
    else:
        volume = base[:8, :12, :14, :]

    result = resize3d(volume, size, interpolation=cv2.INTER_NEAREST, antialias=False)
    expected = resize3d(volume.astype(np.float32), size, interpolation=cv2.INTER_NEAREST, antialias=False).astype(
        np.float16,
    )

    assert result.dtype == np.float16
    assert result.shape == (*size, channels)
    np.testing.assert_array_equal(result.view(np.uint16), expected.view(np.uint16))


def test_resize3d_float16_nearest_with_antialias_uses_area_filtering() -> None:
    volume = np.zeros((4, 8, 8, 1), dtype=np.float16)
    volume[:, 0, 0, 0] = np.float16(4.0)

    result = resize3d(volume, (4, 4, 4), interpolation=cv2.INTER_NEAREST, antialias=True)

    assert result.dtype == np.float16
    assert result[0, 0, 0, 0] == np.float16(1.0)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 5, 9])
@pytest.mark.parametrize(
    ("shape", "size"),
    [
        ((4, 16, 20), (8, 32, 40)),
        ((8, 32, 40), (4, 16, 20)),
        ((4, 16, 20), (4, 32, 40)),
        ((4, 16, 20), (8, 16, 20)),
        ((4, 16, 20), (1, 8, 10)),
        ((4, 1, 1), (8, 1, 1)),
        ((1, 16, 20), (1, 8, 10)),
        ((4, 16, 20), (4, 16, 20)),
    ],
)
def test_resize3d_numpy_out_receives_the_returned_result(
    dtype: type[np.generic],
    channels: int,
    shape: tuple[int, int, int],
    size: tuple[int, int, int],
) -> None:
    volume = (np.random.default_rng(0).random((*shape, channels)) * 255).astype(dtype)
    for interpolation in (cv2.INTER_LINEAR, cv2.INTER_NEAREST):
        expected = resize3d(volume, size, interpolation)
        out = np.zeros_like(expected, order="C")
        batch_item = np.zeros((2, *expected.shape), dtype=dtype)

        assert resize3d(volume, size, interpolation, out=out) is out
        resize3d(volume, size, interpolation, out=batch_item[1])

        np.testing.assert_array_equal(out, expected)
        np.testing.assert_array_equal(batch_item[1], expected)
        assert not batch_item[0].any()


def test_resize3d_numpy_out_accepts_strided_destination() -> None:
    volume = np.random.default_rng(1).integers(0, 256, (4, 16, 20, 3), dtype=np.uint8)
    out = np.zeros((8, 32, 80, 3), dtype=np.uint8)[:, :, ::2]

    resize3d(volume, (8, 32, 40), out=out)

    np.testing.assert_array_equal(out, resize3d(volume, (8, 32, 40)))


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize("size", [(8, 32, 40), (4, 16, 20)])
def test_resize3d_torch_out_receives_the_returned_result(
    dtype: type[np.generic],
    channels: int,
    size: tuple[int, int, int],
) -> None:
    array = (np.random.default_rng(2).random((channels, 4, 16, 20)) * 255).astype(dtype)
    volume = torch.from_numpy(array)
    expected = resize3d(volume, size)
    out = torch.empty_like(expected)

    assert resize3d(volume, size, out=out) is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_resize3d_numpy_identity_out_may_overlap_a_transposed_input() -> None:
    storage = np.random.default_rng(3).integers(0, 256, 4 * 16 * 20 * 3 + 3, dtype=np.uint8)
    volume = storage[:-3].reshape(16, 20, 4, 3).transpose(2, 0, 1, 3)
    out = storage[3:].reshape(4, 16, 20, 3)
    expected = volume.copy()

    resize3d(volume, (4, 16, 20), out=out)

    np.testing.assert_array_equal(out, expected)
