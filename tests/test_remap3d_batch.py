# ruff: noqa: S101
"""Batch contracts and differential tests for ``remap3d``."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch

from albucore import remap3d
from tests.volume_batch import tensor_batch, volume_batch


def _grid(size: tuple[int, int, int]) -> np.ndarray:
    """Build one nonlinear normalized shared grid with coordinates inside and outside the volume."""
    depth, height, width = size
    z, y, x = np.meshgrid(
        np.linspace(-1.2, 1.1, depth, dtype=np.float32),
        np.linspace(-0.9, 1.2, height, dtype=np.float32),
        np.linspace(-1.1, 0.8, width, dtype=np.float32),
        indexing="ij",
    )
    x += np.float32(0.07) * np.sin(y * np.float32(2.0))
    return np.stack((x, y, z), axis=-1)


def _identity_grid(size: tuple[int, int, int]) -> np.ndarray:
    """Create the normalized identity pull grid for a voxel-center volume."""
    axes = [((np.arange(length, dtype=np.float32) * 2.0 + 1.0) / length) - 1.0 for length in size]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    return np.stack((x, y, z), axis=-1)


@pytest.mark.parametrize("volume_container", ["numpy", "tensor"])
@pytest.mark.parametrize("grid_container", ["numpy", "tensor"])
@pytest.mark.parametrize("batch_size", [1, 4], ids=("n1", "n4"))
@pytest.mark.parametrize("dtype", [np.uint8, np.float32], ids=("uint8", "float32"))
@pytest.mark.parametrize("channels", [1, 5], ids=("c1", "c5"))
@pytest.mark.parametrize("interpolation", [cv2.INTER_NEAREST, cv2.INTER_LINEAR], ids=("nearest", "linear"))
@pytest.mark.parametrize(
    ("border_mode", "fill"),
    [
        (cv2.BORDER_CONSTANT, (11.0, 23.0, 37.0, 41.0, 53.0)),
        (cv2.BORDER_CONSTANT, 17.0),
        (cv2.BORDER_REPLICATE, None),
    ],
    ids=("per_channel_fill", "scalar_fill", "replicate"),
)
def test_remap3d_batch_matches_stacked_single_volume_calls(  # noqa: PLR0913, PLR0917
    volume_container: str,
    grid_container: str,
    batch_size: int,
    dtype: type[np.uint8 | np.float32],
    channels: int,
    interpolation: int,
    border_mode: int,
    fill: float | tuple[float, ...] | None,
) -> None:
    source = volume_batch(dtype, channels=channels, batch=batch_size)
    volumes = source if volume_container == "numpy" else tensor_batch(source)
    grid_numpy = _grid((2, 5, 4))
    grid = grid_numpy if grid_container == "numpy" else torch.from_numpy(grid_numpy.copy())
    channel_fill = fill[:channels] if isinstance(fill, tuple) else fill
    result = remap3d(
        volumes,
        grid,
        interpolation=interpolation,
        border_mode=border_mode,
        border_value=channel_fill,
    )

    if volume_container == "numpy":
        expected = np.stack(
            [
                remap3d(
                    item,
                    grid,
                    interpolation=interpolation,
                    border_mode=border_mode,
                    border_value=channel_fill,
                )
                for item in volumes
            ],
        )
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, expected)
        assert result.shape == (batch_size, 2, 5, 4, channels)
    else:
        expected = torch.stack(
            [
                remap3d(
                    item,
                    grid,
                    interpolation=interpolation,
                    border_mode=border_mode,
                    border_value=channel_fill,
                )
                for item in volumes
            ],
        )
        assert isinstance(result, torch.Tensor)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        assert result.shape == (batch_size, channels, 2, 5, 4)

    assert result.dtype == (dtype if volume_container == "numpy" else torch.from_numpy(np.empty((), dtype=dtype)).dtype)


@pytest.mark.parametrize("container", ["numpy", "tensor"])
def test_remap3d_batch_identity_grid_allocates_and_empty_batch_uses_grid_shape(container: str) -> None:
    """Remap never scans for identity, and empty output sizes come from the shared grid."""
    source = volume_batch(np.float32, channels=3)
    volumes = source if container == "numpy" else tensor_batch(source)
    identity_grid = _identity_grid((3, 4, 5))
    result = remap3d(volumes, identity_grid, interpolation=cv2.INTER_NEAREST)
    expected = np.stack([remap3d(item, identity_grid, interpolation=cv2.INTER_NEAREST) for item in source])
    assert result is not volumes
    if isinstance(result, np.ndarray):
        np.testing.assert_array_equal(result, expected)
        assert not np.shares_memory(result, volumes)
        empty = np.empty((0, 3, 4, 5, 3), dtype=np.float32)
    else:
        torch.testing.assert_close(result, torch.from_numpy(expected).permute(0, 4, 1, 2, 3), rtol=0, atol=0)
        empty = tensor_batch(np.empty((0, 3, 4, 5, 3), dtype=np.float32))

    empty_result = remap3d(empty, _grid((1, 2, 6)))
    assert empty_result.shape == ((0, 1, 2, 6, 3) if container == "numpy" else (0, 3, 1, 2, 6))
    assert empty_result.dtype == empty.dtype


def test_remap3d_batch_accepts_positive_strides_and_preserves_inputs() -> None:
    source = volume_batch(np.float32, channels=3, batch=2)
    volumes = source[:, :, :, ::-1, :]
    original = volumes.copy()
    grid_storage = np.empty((2, 5, 4, 6), dtype=np.float32)
    grid = grid_storage[..., ::2]
    grid[...] = _grid((2, 5, 4))
    grid_original = grid.copy()

    result = remap3d(volumes, grid, interpolation=cv2.INTER_LINEAR)
    expected = np.stack([remap3d(item, grid, interpolation=cv2.INTER_LINEAR) for item in volumes])

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(volumes, original)
    np.testing.assert_array_equal(grid, grid_original)
    assert not np.shares_memory(result, volumes)
    assert not np.shares_memory(result, grid)


def test_remap3d_batch_accepts_read_only_numpy_input() -> None:
    volumes = volume_batch(np.float32, channels=1, batch=4)
    volumes.setflags(write=False)
    grid = _grid((2, 5, 4))
    expected = np.stack([remap3d(item, grid) for item in volumes])

    result = remap3d(volumes, grid)

    np.testing.assert_array_equal(result, expected)
    assert not volumes.flags.writeable


def test_remap3d_batch_tensor_result_can_feed_a_trainable_torch_module() -> None:
    volumes = tensor_batch(volume_batch(np.float32, channels=3, batch=2)).contiguous()
    volumes_original = volumes.clone()
    grid = torch.from_numpy(_grid((3, 4, 5)))
    grid_original = grid.clone()
    layer = torch.nn.Conv3d(3, 1, kernel_size=1)

    result = remap3d(volumes, grid)
    assert result.untyped_storage().data_ptr() != volumes.untyped_storage().data_ptr()
    assert result.untyped_storage().data_ptr() != grid.untyped_storage().data_ptr()
    torch.testing.assert_close(volumes, volumes_original, rtol=0, atol=0)
    torch.testing.assert_close(grid, grid_original, rtol=0, atol=0)
    layer(result).sum().backward()

    assert layer.weight.grad is not None


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(4, 9, 4, 6, 8), (2, 4, 1, 6, 8), (2, 4, 4, 1, 8), (2, 4, 4, 6, 1)])
def test_remap3d_batch_nearest_replicate_index_select_matches_grid_sample(
    dtype: torch.dtype,
    shape: tuple[int, int, int, int, int],
) -> None:
    rng = np.random.default_rng(336)
    n, c, d, h, w = shape
    vol = torch.from_numpy(rng.integers(0, 256, shape, dtype=np.uint8)).to(dtype).contiguous()
    special = torch.tensor([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, float("nan")], dtype=torch.float32)
    out_shape = (3, 4, 5)
    grid = special.repeat((3 * 4 * 5 * 3) // 8 + 1)[: 3 * 4 * 5 * 3].reshape(*out_shape, 3)

    actual = remap3d(vol, grid, interpolation=cv2.INTER_NEAREST, border_mode=cv2.BORDER_REPLICATE)
    assert actual.dtype == dtype
    assert actual.shape == (n, c, *out_shape)
    assert actual.is_contiguous()
    assert actual.untyped_storage().data_ptr() != vol.untyped_storage().data_ptr()

    expected = torch.stack(
        [
            remap3d(vol[i], grid, interpolation=cv2.INTER_NEAREST, border_mode=cv2.BORDER_REPLICATE)
            for i in range(n)
        ],
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
