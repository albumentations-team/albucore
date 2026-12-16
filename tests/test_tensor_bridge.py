"""Contract tests for channel-last NumPy views on channel-first CPU Tensors."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest
import torch

from albucore import (
    add,
    apply_uint8_lut,
    clip,
    convert_dtype,
    exp,
    gaussian_blur3d,
    get_num_channels,
    hflip,
    is_grayscale_image,
    is_rgb_image,
    matmul,
    mean,
    mean_std,
    multiply,
    multiply_add,
    pairwise_distances_squared,
    reduce_sum,
    resize3d,
    std,
    vflip,
)
from albucore._types import TensorLayout
from albucore.tensor_bridge import (
    dispatch_tensor_image,
    numpy_to_tensor_layout,
    numpy_to_tensor_storage,
    tensor_to_numpy_channel_last,
    tensor_to_numpy_storage,
)


@pytest.mark.parametrize(
    ("layout", "shape", "channel_axis"),
    [
        ("CHW", (3, 7, 11), 0),
        ("NCHW", (2, 3, 7, 11), 1),
        ("CDHW", (3, 5, 7, 11), 0),
        ("NCDHW", (2, 3, 5, 7, 11), 1),
    ],
)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
def test_tensor_bridge_uses_views_and_restores_declared_layout(
    layout: TensorLayout,
    shape: tuple[int, ...],
    channel_axis: int,
    dtype: torch.dtype,
) -> None:
    tensor = torch.arange(np.prod(shape), dtype=torch.float32).reshape(shape).to(dtype)

    array = tensor_to_numpy_channel_last(tensor, layout)
    restored = numpy_to_tensor_layout(array, layout)

    assert array.shape[-1] == shape[channel_axis]
    assert array.dtype == tensor.numpy().dtype
    assert np.shares_memory(array, tensor.numpy())
    assert restored.shape == tensor.shape
    assert restored.dtype == tensor.dtype
    assert restored.untyped_storage() == tensor.untyped_storage()
    assert restored.data_ptr() == tensor.data_ptr()
    torch.testing.assert_close(restored, tensor)


def test_tensor_storage_rejects_overlapping_transpose_copy() -> None:
    source = torch.arange(48, dtype=torch.float16).reshape(3, 4, 4)[1]
    before = source.clone()

    result = numpy_to_tensor_storage(tensor_to_numpy_storage(source).T)

    torch.testing.assert_close(result, before.T, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="single memory location"):
        source.copy_(result)
    torch.testing.assert_close(source, before, atol=0, rtol=0)


@pytest.mark.parametrize("view", ["slice", "buffer", "window", "broadcast"])
def test_tensor_storage_keeps_tensor_owner_through_numpy_views(view: str) -> None:
    source = torch.arange(60, dtype=torch.int16).reshape(3, 4, 5)[1:]
    array = tensor_to_numpy_storage(source)
    if view == "slice":
        array = array[:, 1:, 1::2]
        expected = source[:, 1:, 1::2]
    elif view == "buffer":
        array = np.frombuffer(array.data, dtype=np.int16)[1:]
        expected = source.flatten()[1:]
    elif view == "window":
        array = np.lib.stride_tricks.sliding_window_view(array, 2, axis=-1, writeable=True)
        expected = source.unfold(-1, 2, 1)
    else:
        array = np.broadcast_to(array[:1], array.shape)
        array.setflags(write=True)
        expected = source[:1].expand_as(source)

    result = numpy_to_tensor_storage(array)

    torch.testing.assert_close(result, expected, atol=0, rtol=0, check_stride=True)
    assert result.storage_offset() == expected.storage_offset()
    assert result.untyped_storage() == source.untyped_storage()


@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("empty_owner", [False, True])
def test_tensor_storage_preserves_empty_view_owner(contiguous: bool, empty_owner: bool) -> None:
    source = torch.arange(24, dtype=torch.int16).reshape(4, 6)[1:]
    if empty_owner:
        source = source[:0, 1:]
    array = tensor_to_numpy_storage(source)[:0, 1:]

    result = numpy_to_tensor_storage(array, contiguous=contiguous)

    assert result.untyped_storage() == source.untyped_storage()
    assert result.storage_offset() == source.storage_offset() + (0 if empty_owner else 1)
    np.testing.assert_array_equal(result.numpy(), array, strict=True)


@pytest.mark.parametrize(("step", "contiguous"), [(1, False), (1, True), (2, False)])
def test_tensor_storage_copies_view_beyond_owner_storage(step: int, contiguous: bool) -> None:
    backing = np.arange(8, dtype=np.int16)
    source = torch.from_numpy(backing[:4])
    expected = backing[::step]
    # The view extends past the Tensor's storage but stays within the live NumPy allocation.
    array = np.lib.stride_tricks.as_strided(source.numpy(), shape=expected.shape, strides=expected.strides)

    result = numpy_to_tensor_storage(array, contiguous=contiguous)

    np.testing.assert_array_equal(result.numpy(), expected, strict=True)
    assert not np.shares_memory(result.numpy(), backing)


def test_tensor_storage_wraps_arrays_with_a_non_numpy_owner_named_dummy_array() -> None:
    backing = np.arange(8, dtype=np.int16)
    wrapper = type("DummyArray", (), {"__module__": None, "__array_interface__": backing.__array_interface__})()
    array = np.asarray(wrapper)

    result = numpy_to_tensor_storage(array)

    assert np.shares_memory(result.numpy(), backing)


@pytest.mark.parametrize("contiguous", [False, True])
def test_tensor_storage_copies_reinterpreted_dtype(contiguous: bool) -> None:
    source = torch.arange(24, dtype=torch.int32).reshape(4, 6)[1:]
    before = source.clone()
    array = tensor_to_numpy_storage(source).view(np.float32)

    result = numpy_to_tensor_storage(array, contiguous=contiguous)

    np.testing.assert_array_equal(result.numpy(), array, strict=True)
    result.fill_(137)
    torch.testing.assert_close(source, before, atol=0, rtol=0)


def test_tensor_storage_copies_unaligned_tensor_offset() -> None:
    source = torch.arange(8, dtype=torch.int16)
    before = source.clone()
    array = np.ndarray((4,), dtype=np.int16, buffer=source.numpy(), offset=1)

    result = numpy_to_tensor_storage(array)

    np.testing.assert_array_equal(result.numpy(), array, strict=True)
    result.fill_(137)
    torch.testing.assert_close(source, before, atol=0, rtol=0)


def test_contiguous_tensor_storage_reuses_tensor_owner_when_already_dense() -> None:
    source = torch.arange(24, dtype=torch.int64).reshape(4, 6)[1:]
    array = tensor_to_numpy_storage(source)

    result = numpy_to_tensor_storage(array, contiguous=True)

    assert result.untyped_storage() == source.untyped_storage()
    assert result.storage_offset() == source.storage_offset()
    torch.testing.assert_close(result, source, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32, np.int32])
@pytest.mark.parametrize(
    ("layout", "shape", "axes"),
    [
        ("CHW", (109, 113, 3), (2, 0, 1)),
        ("NCHW", (4, 75, 83, 2), (0, 3, 1, 2)),
        ("CDHW", (4, 37, 43, 4), (3, 0, 1, 2)),
        ("NCDHW", (2, 4, 37, 43, 3), (0, 4, 1, 2, 3)),
    ],
)
@pytest.mark.parametrize("storage", ["packed", "crop", "reverse", "foreign"])
def test_contiguous_tensor_layout_preserves_bits(
    dtype: type[np.generic],
    layout: TensorLayout,
    shape: tuple[int, ...],
    axes: tuple[int, ...],
    storage: str,
) -> None:
    rng = np.random.default_rng(137)
    bits = {np.uint8: np.uint8, np.float16: np.uint16, np.float32: np.uint32, np.int32: np.uint32}[dtype]
    array = rng.integers(0, np.iinfo(bits).max, shape, dtype=bits, endpoint=True).view(dtype)
    if storage == "crop":
        array = array[..., 1:-1, :]
    elif storage == "reverse":
        array = array[..., ::-1, :]
    elif storage == "foreign":
        array = array.byteswap().view(array.dtype.newbyteorder("S"))
    array.setflags(write=False)

    result = numpy_to_tensor_layout(array, layout, contiguous=True)

    expected = np.ascontiguousarray(array.transpose(axes), dtype=np.dtype(dtype))
    assert result.is_contiguous()
    assert result.numpy().dtype == dtype
    np.testing.assert_array_equal(result.numpy().view(bits), expected.view(bits))
    assert not np.shares_memory(result.numpy(), array)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32, np.int16])
@pytest.mark.parametrize("channels", [3, 5])
@pytest.mark.parametrize("layout", ["CHW", "NCHW", "CDHW", "NCDHW"])
@pytest.mark.parametrize("view", ["vertical", "double", "transpose", "rotate90"])
def test_contiguous_tensor_layout_preserves_oriented_planes(
    dtype: type[np.generic],
    channels: int,
    layout: TensorLayout,
    view: str,
) -> None:
    batch = layout.startswith("N")
    shape = (*((2,) if batch else ()), *((2,) if "D" in layout else ()), 181, 193, channels)
    bits = {np.uint8: np.uint8, np.float16: np.uint16, np.float32: np.uint32, np.int16: np.uint16}[dtype]
    rng = np.random.default_rng(137)
    original = rng.integers(0, np.iinfo(bits).max, shape, dtype=bits, endpoint=True).view(dtype)
    array = {
        "vertical": original[..., ::-1, :, :],
        "double": original[..., ::-1, ::-1, :],
        "transpose": original.swapaxes(-3, -2),
        "rotate90": np.rot90(original, axes=(-3, -2)),
    }[view]
    array.setflags(write=False)

    result = numpy_to_tensor_layout(array, layout, contiguous=True)

    assert result.is_contiguous()
    assert result.numpy().dtype == array.dtype
    np.testing.assert_array_equal(result.numpy().view(bits), np.moveaxis(array, -1, int(batch)).view(bits))


def test_contiguous_tensor_layout_shares_dense_singleton_spatial_storage() -> None:
    array = np.arange(8192 * 3, dtype=np.uint8).reshape(8192, 1, 1, 3)

    result = numpy_to_tensor_layout(array, "NCHW", contiguous=True)

    assert result.is_contiguous()
    assert np.shares_memory(result.numpy(), array)
    np.testing.assert_array_equal(result.numpy(), array.transpose(0, 3, 1, 2), strict=True)


def test_contiguous_tensor_layout_repairs_odd_singleton_stride() -> None:
    array = np.ndarray((3, 1, 1), dtype=np.int16, strides=(2, 1, 2))
    array[:, 0, 0] = [17, 29, 53]

    result = numpy_to_tensor_layout(array, "CHW", contiguous=True)

    assert result.is_contiguous()
    np.testing.assert_array_equal(result.numpy(), array.transpose(2, 0, 1), strict=True)


def test_contiguous_tensor_storage_wraps_dense_scalar_data() -> None:
    array = np.arange(19, dtype=np.int64).reshape(19, 1)

    assert np.shares_memory(numpy_to_tensor_storage(array, contiguous=True).numpy(), array)
    flipped = numpy_to_tensor_storage(array[:, ::-1], contiguous=True)
    np.testing.assert_array_equal(flipped.numpy(), array)
    assert not np.shares_memory(flipped.numpy(), array)


def test_tensor_layout_copies_read_only_array_in_memory_order() -> None:
    source = np.arange(7 * 11 * 3, dtype=np.float32).reshape(7, 11, 3)
    source.setflags(write=False)

    result = numpy_to_tensor_layout(source, "CHW")

    assert result.stride() == (1, 33, 3)
    assert not np.shares_memory(result.numpy(), source)
    np.testing.assert_array_equal(result.numpy(), source.transpose(2, 0, 1))


@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("byte_order", ["=", "S"])
@pytest.mark.parametrize(("shape", "strides"), [((3, 5), (11, 2)), ((3, 1), (2, 1))])
def test_tensor_storage_normalizes_byte_order_and_unaligned_strides(
    contiguous: bool,
    byte_order: str,
    shape: tuple[int, int],
    strides: tuple[int, int],
) -> None:
    dtype = np.dtype(np.int16).newbyteorder(byte_order)
    source = np.ndarray(shape, dtype=dtype, buffer=bytearray(32), strides=strides)
    source[...] = np.arange(source.size, dtype=np.int16).reshape(source.shape) + 137

    result = numpy_to_tensor_storage(source, contiguous=contiguous)

    assert result.dtype == torch.int16
    assert result.is_contiguous()
    np.testing.assert_array_equal(result.numpy(), source)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.int32, np.int64])
@pytest.mark.parametrize("rows", [slice(None), slice(None, None, -1)])
def test_contiguous_tensor_storage_preserves_reversed_label_bits(dtype: type[np.generic], rows: slice) -> None:
    limits = np.iinfo(dtype)
    labels = np.random.default_rng(137).integers(limits.min, limits.max, (3, 181, 193), dtype=dtype, endpoint=True)
    labels = labels[..., rows, ::-1]

    result = numpy_to_tensor_storage(labels, contiguous=True)

    assert result.is_contiguous()
    np.testing.assert_array_equal(result.numpy(), labels, strict=True)


@pytest.mark.parametrize("layout", ["CHW", "NCHW", "CDHW", "NCDHW"])
def test_tensor_router_returns_the_original_tensor_for_identity(layout: Any) -> None:
    shape = {"CHW": (3, 7, 11), "NCHW": (2, 3, 7, 11), "CDHW": (3, 5, 7, 11), "NCDHW": (2, 3, 5, 7, 11)}[layout]
    tensor = torch.rand(shape, dtype=torch.float16)

    result = dispatch_tensor_image(tensor, layout, lambda image: image)

    assert result is tensor


def test_batched_tensor_router_restores_a_transformed_view() -> None:
    tensor = torch.arange(2 * 3 * 5 * 7, dtype=torch.float32).reshape(2, 3, 5, 7)

    result = dispatch_tensor_image(tensor, "NCHW", lambda image: image[:, ::-1, :])

    assert result is not tensor
    torch.testing.assert_close(result, tensor.flip(-1))


def test_tensor_router_requires_layout_when_numpy_kernel_needs_channels() -> None:
    tensor = torch.rand((3, 7, 11), dtype=torch.float16)

    with pytest.raises(TypeError, match="explicit layout"):
        tensor_to_numpy_channel_last(tensor, None)


def test_layout_aware_tensor_shape_helpers_and_clip() -> None:
    tensor = torch.linspace(-1, 2, steps=3 * 5 * 7, dtype=torch.float32).reshape(3, 5, 7)

    assert get_num_channels(tensor, layout="CHW") == 3
    assert is_rgb_image(tensor, layout="CHW")
    assert not is_grayscale_image(tensor, layout="CHW")
    assert clip(tensor, np.dtype(np.float16)).dtype == torch.float16


def test_tensor_unary_output_mutates_leaf_view_and_its_alias() -> None:
    base = torch.linspace(0.1, 0.9, steps=12, dtype=torch.float16)
    view = base.view(3, 4)
    original = base.clone()

    result = exp(view, out=view)

    assert result is view
    torch.testing.assert_close(base, torch.exp(original))


def test_tensor_dtype_conversion_preserves_container_and_float16_policy() -> None:
    half = torch.tensor([0.0, 0.3333, 1.25], dtype=torch.float16)
    uint8 = torch.tensor([0, 127, 255], dtype=torch.uint8)

    assert convert_dtype(half, np.float16) is half
    torch.testing.assert_close(convert_dtype(uint8, np.float32), uint8.to(torch.float32) / 255.0)
    torch.testing.assert_close(convert_dtype(half, np.dtype(np.float32)), half.to(torch.float32))
    torch.testing.assert_close(convert_dtype(half, np.dtype(np.float16)), half)
    torch.testing.assert_close(
        convert_dtype(torch.tensor([0.5 / 255, 1.0], dtype=torch.float16), np.dtype(np.uint8)),
        torch.tensor([0, 255], dtype=torch.uint8),
    )


def test_spatial_tensor_results_can_feed_trainable_operations() -> None:
    volume = torch.rand((1, 3, 4, 5), dtype=torch.float16)
    outputs = (
        resize3d(volume, (5, 6, 7)),
        gaussian_blur3d(volume, sigma=0.5, kernel_size=3),
    )

    for output in outputs:
        assert not output.is_inference()
        scale = torch.nn.Parameter(torch.tensor(1.0, dtype=output.dtype))
        (output * scale).sum().backward()
        assert scale.grad is not None


def test_contiguous_float16_tensor_to_uint8_stays_within_one_over_full_half_domain() -> None:
    half_bits = np.arange(1 << 16, dtype=np.uint16).reshape(256, 256, 1)
    half_values = torch.from_numpy(half_bits.view(np.float16).copy())

    actual = convert_dtype(half_values, np.dtype(np.uint8))
    reference = convert_dtype(half_values.to(torch.float32), np.dtype(np.uint8))

    difference = (actual.to(torch.int16) - reference.to(torch.int16)).abs()
    assert int(difference.max()) <= 1


def test_float16_tensor_to_uint8_uses_wide_rounding_for_unrepresentable_scale() -> None:
    half_bits = np.arange(1 << 16, dtype=np.uint16).reshape(256, 256, 1)
    half_values = torch.from_numpy(half_bits.view(np.float16).copy())

    actual = convert_dtype(half_values, np.dtype(np.uint8), max_value=17.3)
    reference = convert_dtype(half_values.to(torch.float32), np.dtype(np.uint8), max_value=17.3)

    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
def test_matrix_routers_accept_tensor_inputs_and_preserve_output_policy(dtype: torch.dtype) -> None:
    first = torch.arange(15, dtype=torch.float32).reshape(5, 3).to(dtype)
    second = torch.arange(12, dtype=torch.float32).reshape(3, 4).to(dtype)

    product = matmul(first, second)
    distances = pairwise_distances_squared(first, first)

    assert isinstance(product, torch.Tensor)
    assert product.dtype == dtype
    assert product.shape == (5, 4)
    assert distances.dtype == torch.float32
    torch.testing.assert_close(product, torch.from_numpy(first.numpy() @ second.numpy()))
    torch.testing.assert_close(distances, torch.from_numpy(pairwise_distances_squared(first.numpy(), first.numpy())))


@pytest.mark.parametrize(
    ("layout", "shape"),
    [
        ("CHW", (3, 5, 7)),
        ("NCHW", (2, 3, 5, 7)),
        ("CDHW", (3, 4, 5, 7)),
        ("NCDHW", (2, 3, 4, 5, 7)),
    ],
)
@pytest.mark.parametrize("image_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("operand_dtype", [torch.float16, torch.float32])
def test_tensor_add_field_preserves_input_dtype_and_layout(
    layout: str,
    shape: tuple[int, ...],
    image_dtype: torch.dtype,
    operand_dtype: torch.dtype,
) -> None:
    image = torch.linspace(-0.75, 0.875, steps=int(np.prod(shape)), dtype=torch.float32).reshape(shape).to(image_dtype)
    operand = torch.full(shape, 0.015625, dtype=operand_dtype)
    expected = (image.to(torch.float32) + operand.to(torch.float32)).to(image_dtype)

    result = add(image, operand, layout=layout)

    assert result.dtype == image_dtype
    assert result.shape == image.shape
    assert result.data_ptr() != image.data_ptr()
    torch.testing.assert_close(result, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("layout", "shape"),
    [
        ("CHW", (3, 5, 7)),
        ("NCHW", (2, 3, 5, 7)),
        ("CDHW", (3, 4, 5, 7)),
        ("NCDHW", (2, 3, 4, 5, 7)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_tensor_multiply_field_preserves_input_dtype_and_layout(
    layout: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    image = torch.linspace(0.125, 0.875, steps=int(np.prod(shape)), dtype=torch.float32).reshape(shape).to(dtype)
    factor = torch.full(shape, 1.015625, dtype=dtype)
    expected = (image.to(torch.float32) * factor.to(torch.float32)).to(dtype)

    result = multiply(image, factor, layout=layout)

    assert result.dtype == dtype
    assert result.shape == image.shape
    assert result.data_ptr() != image.data_ptr()
    torch.testing.assert_close(result, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("layout", "numpy_shape", "tensor_permutation"),
    [
        ("CHW", (5, 7, 3), (2, 0, 1)),
        ("NCHW", (2, 5, 7, 3), (0, 3, 1, 2)),
        ("CDHW", (4, 5, 7, 3), (3, 0, 1, 2)),
        ("NCDHW", (2, 4, 5, 7, 3), (0, 4, 1, 2, 3)),
    ],
)
def test_tensor_multiply_add_preserves_two_step_half_rounding(
    layout: TensorLayout,
    numpy_shape: tuple[int, ...],
    tensor_permutation: tuple[int, ...],
) -> None:
    source = np.linspace(0.125, 0.875, num=int(np.prod(numpy_shape)), dtype=np.float32)
    source = source.reshape(numpy_shape).astype(np.float16)
    image = torch.from_numpy(source).permute(tensor_permutation).contiguous()
    channels = numpy_shape[-1]
    factor = np.array([1.125, 1.0, 0.875] * ((channels + 2) // 3), dtype=np.float32)[:channels]
    bias = np.array([0.25, -0.125, 0.125] * ((channels + 2) // 3), dtype=np.float32)[:channels]
    expected = numpy_to_tensor_layout(multiply_add(source, factor, bias), layout)

    result = multiply_add(image, factor, bias, layout=layout)

    assert result.dtype == torch.float16
    assert result.shape == image.shape
    assert result.data_ptr() != image.data_ptr()
    torch.testing.assert_close(result, expected, rtol=0.0, atol=0.0)


def test_uint8_lut_accepts_tensors_and_returns_supplied_output() -> None:
    image = torch.arange(3 * 7 * 9, dtype=torch.uint8).reshape(3, 7, 9)
    shared_lut = (255 - np.arange(256, dtype=np.uint16)).astype(np.uint8)
    expected = torch.from_numpy(shared_lut[image.numpy()])

    result = apply_uint8_lut(image, shared_lut)
    assert result.dtype == torch.uint8
    torch.testing.assert_close(result, expected)
    destination = image.clone()
    returned = apply_uint8_lut(destination, shared_lut, out=destination)
    if returned is not destination:
        pytest.fail("shared LUT did not return the alias output")
    torch.testing.assert_close(destination, expected)

    channel_luts = np.stack([(np.arange(256, dtype=np.uint16) + index * 13) % 256 for index in range(3)], axis=-1)
    channel_luts = channel_luts.astype(np.uint8)[:, None, :]
    channel_last = image.permute(1, 2, 0).numpy()
    expected_channelwise = torch.from_numpy(apply_uint8_lut(channel_last, channel_luts)).permute(2, 0, 1)
    channel_output = torch.empty_like(image)
    channelwise = apply_uint8_lut(image, channel_luts, out=channel_output, layout="CHW")
    if channelwise is not channel_output:
        pytest.fail("per-channel LUT did not return the supplied output")
    torch.testing.assert_close(channelwise, expected_channelwise)


@pytest.mark.parametrize("shape", [(3, 128, 160), (9, 128, 160), (3, 240, 320), (1, 480, 640)])
def test_tensor_shared_lut_large_contiguous_preserves_source_and_output(shape: tuple[int, ...]) -> None:
    values = np.arange(int(np.prod(shape)), dtype=np.uint8).reshape(shape)
    image = torch.from_numpy(values)
    source = image.clone()
    lut = ((np.arange(256, dtype=np.uint16) * 73 + 19) % 256).astype(np.uint8)
    expected = torch.from_numpy(lut[image.numpy()])

    result = apply_uint8_lut(image, lut)

    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(image, source, rtol=0, atol=0)
    if result.data_ptr() == image.data_ptr():
        pytest.fail("allocating shared LUT must return independent storage")

    output = torch.empty_like(image)
    returned = apply_uint8_lut(image, lut, out=output)
    if returned is not output:
        pytest.fail("shared LUT must return the supplied output")
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(image, source, rtol=0, atol=0)


def test_tensor_shared_lut_supports_strided_alias_output() -> None:
    backing = torch.arange(3 * 7 * 18, dtype=torch.uint8).reshape(3, 7, 18)
    image = backing[..., ::2]
    lut = ((np.arange(256, dtype=np.uint16) * 73 + 19) % 256).astype(np.uint8)
    expected = torch.from_numpy(lut[image.numpy().copy()])

    result = apply_uint8_lut(image, lut, out=image)

    if result is not image:
        pytest.fail("shared LUT must return the strided alias output")
    torch.testing.assert_close(image, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("numpy_shape", "torch_layout", "torch_shape", "tensor_permutation"),
    [
        ((5, 7, 3), "CHW", (3, 5, 7), (2, 0, 1)),
        ((2, 5, 7, 3), "NCHW", (2, 3, 5, 7), (0, 3, 1, 2)),
        ((4, 5, 7, 3), "CDHW", (3, 4, 5, 7), (3, 0, 1, 2)),
        ((2, 4, 5, 7, 3), "NCDHW", (2, 3, 4, 5, 7), (0, 4, 1, 2, 3)),
    ],
)
def test_horizontal_and_vertical_flips_use_spatial_axes(
    numpy_shape: tuple[int, ...],
    torch_layout: str,
    torch_shape: tuple[int, ...],
    tensor_permutation: tuple[int, ...],
) -> None:
    image = np.arange(np.prod(numpy_shape), dtype=np.float16).reshape(numpy_shape)
    tensor = torch.from_numpy(image).permute(tensor_permutation)
    expected_horizontal = image[..., ::-1, :]
    expected_vertical = image[..., ::-1, :, :]

    np.testing.assert_array_equal(hflip(image), expected_horizontal)
    np.testing.assert_array_equal(vflip(image), expected_vertical)
    channel_last_permutation = tuple(np.argsort(tensor_permutation))
    torch.testing.assert_close(
        hflip(tensor).permute(channel_last_permutation),
        torch.from_numpy(expected_horizontal.copy()),
    )
    torch.testing.assert_close(
        vflip(tensor).permute(channel_last_permutation),
        torch.from_numpy(expected_vertical.copy()),
    )
    assert tensor.shape == torch_shape


def test_contiguous_float16_tensor_hflip_preserves_special_value_bits() -> None:
    half_bits = np.resize(
        np.array([0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E01, 0x0001, 0x3C00], dtype=np.uint16),
        3 * 5 * 7,
    ).reshape(3, 5, 7)
    image = torch.from_numpy(half_bits.view(np.float16))

    result = hflip(image)
    expected_bits = torch.flip(image.view(torch.int16), dims=(-1,))

    assert torch.equal(result.view(torch.int16), expected_bits)


@pytest.mark.parametrize(
    ("layout", "shape"),
    [("CHW", (3, 5, 7)), ("NCHW", (2, 3, 5, 7)), ("CDHW", (3, 4, 5, 7)), ("NCDHW", (2, 3, 4, 5, 7))],
)
def test_tensor_statistics_restore_scalar_channel_and_explicit_axis_outputs(
    layout: str,
    shape: tuple[int, ...],
) -> None:
    tensor = torch.arange(np.prod(shape), dtype=torch.float16).reshape(shape)
    view = tensor_to_numpy_channel_last(tensor, layout)  # type: ignore[arg-type]

    for axis in (None, "per_channel", (0, 2)):
        actual_mean = mean(tensor, axis, layout=layout)
        actual_std = std(tensor, axis, layout=layout)
        if axis == "per_channel":
            expected_mean = torch.from_numpy(mean(view, axis))
            expected_std = torch.from_numpy(std(view, axis))
        else:
            tensor_to_numpy_axes = {
                "CHW": (2, 0, 1),
                "NCHW": (0, 3, 1, 2),
                "CDHW": (3, 0, 1, 2),
                "NCDHW": (0, 4, 1, 2, 3),
            }[layout]
            numpy_axes = None if axis is None else tuple(tensor_to_numpy_axes[index] for index in axis)
            numpy_values = view
            mean_values = np.mean(numpy_values, axis=numpy_axes, dtype=np.float64)
            std_values = np.std(numpy_values, axis=numpy_axes, dtype=np.float64) + 1e-4
            if numpy_axes is not None:
                reduced_tensor_axes = set(axis)
                remaining_numpy_axes = [axis_index for axis_index in range(tensor.ndim) if axis_index not in numpy_axes]
                desired_numpy_axes = [
                    numpy_axis
                    for tensor_axis, numpy_axis in enumerate(tensor_to_numpy_axes)
                    if tensor_axis not in reduced_tensor_axes
                ]
                permutation = tuple(remaining_numpy_axes.index(axis_index) for axis_index in desired_numpy_axes)
                mean_values = np.transpose(mean_values, permutation)
                std_values = np.transpose(std_values, permutation)
            expected_mean = torch.from_numpy(np.asarray(mean_values, dtype=np.float64))
            expected_std = torch.from_numpy(np.asarray(std_values, dtype=np.float64))
        torch.testing.assert_close(actual_mean, expected_mean, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(actual_std, expected_std, rtol=1e-12, atol=1e-12)

    actual_pair = mean_std(tensor, "per_channel", layout=layout)
    expected_pair = mean_std(view, "per_channel")
    torch.testing.assert_close(actual_pair[0], torch.as_tensor(expected_pair[0], dtype=torch.float64))
    torch.testing.assert_close(actual_pair[1], torch.as_tensor(expected_pair[1], dtype=torch.float64))
    assert reduce_sum(tensor, layout=layout).dtype == torch.float64


@pytest.mark.parametrize("layout", ["CHW", "NCHW"])
@pytest.mark.parametrize("channels", [2, 3, 9])
@pytest.mark.parametrize("keepdims", [False, True])
def test_large_float16_tensor_global_mean_matches_wide_reference(
    layout: str,
    channels: int,
    keepdims: bool,
) -> None:
    batch = 4 if layout == "NCHW" else 1
    source = np.random.default_rng(401).uniform(-1, 1, size=(batch, 128, 160, channels)).astype(np.float16)
    tensor = (
        torch.from_numpy(source).permute(0, 3, 1, 2).contiguous()
        if layout == "NCHW"
        else torch.from_numpy(source[0]).permute(2, 0, 1).contiguous()
    )
    reference = source if layout == "NCHW" else source[0]
    expected = np.mean(reference, dtype=np.float64, keepdims=keepdims)

    result = mean(tensor, "global", keepdims=keepdims, layout=layout)

    assert result.dtype == torch.float64
    assert tuple(result.shape) == expected.shape
    torch.testing.assert_close(result, torch.as_tensor(expected, dtype=torch.float64), rtol=0, atol=1e-7)


@pytest.mark.parametrize("layout", ["CHW", "NCHW", "CDHW", "NCDHW"])
@pytest.mark.parametrize("channels", [1, 3, 9])
@pytest.mark.parametrize("keepdims", [False, True])
def test_large_float16_tensor_per_channel_mean_matches_wide_reference(
    layout: str,
    channels: int,
    keepdims: bool,
) -> None:
    shapes = {
        "CHW": (channels, 240, 320),
        "NCHW": (4, channels, 128, 160),
        "CDHW": (channels, 16, 32, 80),
        "NCDHW": (4, channels, 5, 32, 64),
    }
    image = torch.from_numpy(
        np.random.default_rng(607).uniform(-1, 1, size=shapes[layout]).astype(np.float16),
    )
    channel_axis = 0 if layout in ("CHW", "CDHW") else 1
    axes = tuple(axis for axis in range(image.ndim) if axis != channel_axis)
    expected = image.to(torch.float64).mean(dim=axes, keepdim=keepdims)

    actual = mean(image, "per_channel", keepdims=keepdims, layout=layout)

    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "layout",
    ["CHW", "NCHW", "CDHW", "NCDHW"],
)
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("axis", [None, "per_channel", (0, 2)])
@pytest.mark.parametrize("keepdims", [False, True])
def test_large_float16_tensor_reduce_sum_matches_wide_reference(
    layout: str,
    channels: int,
    axis: Any,
    keepdims: bool,
) -> None:
    shape = {
        "CHW": (channels, 128, 160),
        "NCHW": (4, channels, 64, 64),
        "CDHW": (channels, 16, 32, 32),
        "NCDHW": (4, channels, 4, 32, 32),
    }[layout]
    image = torch.from_numpy(
        np.random.default_rng(727).uniform(-1, 1, size=shape).astype(np.float16),
    )
    channel_axis = 0 if layout in ("CHW", "CDHW") else 1
    if axis is None:
        axes = tuple(range(image.ndim))
    elif axis == "per_channel":
        axes = tuple(index for index in range(image.ndim) if index != channel_axis)
    else:
        axes = axis
    expected = np.sum(image.numpy(), axis=axes, dtype=np.float64, keepdims=keepdims)

    actual = reduce_sum(image, axis, keepdims=keepdims, layout=layout)

    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, torch.as_tensor(expected, dtype=torch.float64), rtol=0, atol=1e-10)


@pytest.mark.parametrize("layout", ["CHW", "NCHW"])
@pytest.mark.parametrize("channels", [1, 3, 9])
@pytest.mark.parametrize("keepdims", [False, True])
def test_large_float16_tensor_global_std_and_mean_std_match_wide_reference(
    layout: str,
    channels: int,
    keepdims: bool,
) -> None:
    batch = 4 if layout == "NCHW" else 1
    source = np.random.default_rng(503).uniform(-1, 1, size=(batch, 128, 160, channels)).astype(np.float16)
    tensor = (
        torch.from_numpy(source).permute(0, 3, 1, 2).contiguous()
        if layout == "NCHW"
        else torch.from_numpy(source[0]).permute(2, 0, 1).contiguous()
    )
    reference = source if layout == "NCHW" else source[0]
    expected_mean = np.mean(reference, dtype=np.float64, keepdims=keepdims)
    expected_std = np.std(reference, dtype=np.float64, keepdims=keepdims) + 1e-4

    actual_std = std(tensor, "global", keepdims=keepdims, layout=layout)
    actual_mean_std = mean_std(tensor, "global", keepdims=keepdims, layout=layout)

    assert actual_std.dtype == torch.float64
    assert tuple(actual_std.shape) == expected_std.shape
    torch.testing.assert_close(actual_std, torch.as_tensor(expected_std), rtol=0, atol=1e-7)
    torch.testing.assert_close(actual_mean_std[0], torch.as_tensor(expected_mean), rtol=0, atol=1e-7)
    torch.testing.assert_close(actual_mean_std[1], torch.as_tensor(expected_std), rtol=0, atol=1e-7)


@pytest.mark.parametrize(
    ("layout", "shape"),
    [
        ("CHW", (1, 480, 640)),
        ("CHW", (1, 768, 1024)),
        ("NCHW", (4, 1, 240, 320)),
    ],
)
@pytest.mark.parametrize("keepdims", [False, True])
def test_large_single_channel_float16_tensor_std_matches_wide_reference(
    layout: str,
    shape: tuple[int, ...],
    keepdims: bool,
) -> None:
    source = np.random.default_rng(809).uniform(-1, 1, size=shape).astype(np.float16)
    image = torch.from_numpy(source)
    expected = np.std(source, dtype=np.float64, keepdims=keepdims) + 1e-4

    actual = std(image, "global", keepdims=keepdims, layout=layout)

    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, torch.as_tensor(expected), rtol=0, atol=1e-7)


def test_large_single_channel_float16_tensor_std_handles_near_constant_input() -> None:
    source = np.full((1, 480, 640), np.float16(0.5), dtype=np.float16)
    source.flat[0] = np.nextafter(source.flat[0], np.float16(np.inf))
    expected = np.std(source, dtype=np.float64) + 1e-4

    actual = std(torch.from_numpy(source), "global", layout="CHW")

    torch.testing.assert_close(actual, torch.as_tensor(expected), rtol=0, atol=1e-12)


def test_large_float16_tensor_std_f32_accumulator_stays_within_tolerance_on_half_domain() -> None:
    bits = np.arange(1 << 16, dtype=np.uint16)
    values = bits.view(np.float16)
    values = values[np.isfinite(values) & (values >= -1.0) & (values <= 1.0)]
    source = np.resize(values, (1, 256, 256)).astype(np.float16)
    expected = np.std(source, dtype=np.float64) + 1e-4

    actual = std(torch.from_numpy(source), "global", layout="CHW")

    torch.testing.assert_close(actual, torch.as_tensor(expected), rtol=0, atol=1e-7)


def test_large_float16_tensor_std_widens_out_of_range_values() -> None:
    source = np.full((1, 480, 640), np.float16(60_000), dtype=np.float16)
    source.flat[::997] = np.nextafter(np.float16(60_000), np.float16(0))
    expected = np.std(source, dtype=np.float64) + 1e-4

    actual = std(torch.from_numpy(source), "global", layout="CHW")

    torch.testing.assert_close(actual, torch.as_tensor(expected), rtol=0, atol=1e-12)


@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_large_float16_tensor_std_preserves_nonfinite_values(value: float) -> None:
    source = np.zeros((1, 480, 640), dtype=np.float16)
    source.flat[0] = value
    with np.errstate(invalid="ignore"):
        expected = np.std(source, dtype=np.float64) + 1e-4
        actual = std(torch.from_numpy(source), "global", layout="CHW")

    np.testing.assert_equal(float(actual), expected)


@pytest.mark.parametrize("first", [np.inf, np.nan])
def test_large_float16_tensor_global_moments_widen_nonfinite_values(first: float) -> None:
    source = np.zeros((128, 160, 3), dtype=np.float16)
    source.flat[0] = first
    tensor = torch.from_numpy(source).permute(2, 0, 1).contiguous()

    with np.errstate(invalid="ignore"):
        actual_mean, actual_std = mean_std(tensor, "global", layout="CHW")
        expected_mean = np.mean(source, dtype=np.float64)
        expected_std = np.std(source, dtype=np.float64) + 1e-4

    np.testing.assert_equal(float(actual_mean), expected_mean)
    np.testing.assert_equal(float(actual_std), expected_std)


@pytest.mark.parametrize(
    ("layout", "shape"),
    [
        ("CHW", (3, 128, 160)),
        ("NCHW", (4, 3, 128, 160)),
        ("CDHW", (3, 16, 32, 32)),
        ("NCDHW", (4, 3, 16, 32, 32)),
    ],
)
@pytest.mark.parametrize(
    ("operation", "values"),
    [("add", [0.125, 0.25, 0.375]), ("multiply", [0.5, 1.0, 1.5])],
)
def test_float16_tensor_vector_arithmetic_uses_declared_channel_axis(
    layout: str,
    shape: tuple[int, ...],
    operation: str,
    values: list[float],
) -> None:
    image = torch.linspace(-1.0, 1.0, steps=int(np.prod(shape)), dtype=torch.float32).reshape(shape).to(torch.float16)
    channel_axis = 0 if layout in ("CHW", "CDHW") else 1
    parameter_shape = [1] * image.ndim
    parameter_shape[channel_axis] = 3
    parameter = torch.tensor(values, dtype=torch.float16).reshape(parameter_shape)
    control = np.asarray(values, dtype=np.float32)

    if operation == "add":
        result = add(image, control, layout=layout)
        expected = image + parameter
    else:
        result = multiply(image, control, layout=layout)
        expected = image * parameter

    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("operation", ["add", "multiply"])
@pytest.mark.parametrize(("contiguous", "value"), [(True, 0.1), (False, 0.125)])
def test_float16_tensor_pointwise_scalar_matches_half_backend(
    operation: str,
    contiguous: bool,
    value: float,
) -> None:
    image = torch.linspace(-1.0, 1.0, steps=3 * 128 * 320, dtype=torch.float32).reshape(3, 128, 320).to(torch.float16)
    if not contiguous:
        image = image[:, :, ::2]

    actual = add(image, value, layout="CHW") if operation == "add" else multiply(image, value, layout="CHW")
    expected = image + value if operation == "add" else image * value

    assert actual.dtype == torch.float16
    assert actual.shape == image.shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("operation", ["add", "multiply"])
def test_float16_tensor_pointwise_unrepresentable_vector_uses_wide_path(operation: str) -> None:
    image = torch.linspace(-1.0, 1.0, steps=3 * 128 * 320, dtype=torch.float32).reshape(3, 128, 320).to(torch.float16)
    values = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    control = torch.from_numpy(values).reshape(3, 1, 1)

    actual = add(image, values, layout="CHW") if operation == "add" else multiply(image, values, layout="CHW")
    expected = (image.to(torch.float32) + control if operation == "add" else image.to(torch.float32) * control).to(
        torch.float16
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("layout", "shape", "numpy_permutation"),
    [
        ("CHW", (3, 5, 7), (1, 2, 0)),
        ("NCHW", (2, 3, 5, 7), (0, 2, 3, 1)),
        ("CDHW", (3, 5, 7, 9), (1, 2, 3, 0)),
        ("NCDHW", (2, 3, 5, 7, 9), (0, 2, 3, 4, 1)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
def test_common_pointwise_tensor_routers_preserve_layout_dtype_and_values(
    layout: str,
    shape: tuple[int, ...],
    numpy_permutation: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    tensor = torch.linspace(0.1, 0.9, steps=int(np.prod(shape)), dtype=torch.float32).reshape(shape).to(dtype)
    channel_last = tensor.permute(numpy_permutation).numpy()
    channel_values = np.linspace(0.125, 0.375, num=channel_last.shape[-1], dtype=np.float32)
    expected = (channel_last.astype(np.float32) + channel_values) * np.float32(1.125) + np.float32(0.125)
    if dtype == torch.uint8:
        image_u8 = torch.arange(int(np.prod(shape)), dtype=torch.uint8).reshape(shape)
        channel_last = image_u8.permute(numpy_permutation).numpy()
        added = np.clip(channel_last.astype(np.int16) + np.trunc(channel_values).astype(np.int16), 0, 255).astype(
            np.uint8,
        )
        lut = np.clip(np.arange(256, dtype=np.float32) * 1.125 + 0.125, 0, 255).astype(np.uint8)
        expected = lut[added]
        result = multiply_add(add(image_u8, channel_values, layout=layout), 1.125, 0.125, layout=layout)
    else:
        result = multiply_add(add(tensor, channel_values, layout=layout), 1.125, 0.125, layout=layout)
        expected = expected.astype(np.float16 if dtype == torch.float16 else np.float32)

    expected_shape = tensor.shape if dtype != torch.uint8 else image_u8.shape
    assert result.shape == expected_shape
    assert result.dtype == dtype
    result_last = result.permute(numpy_permutation).numpy()
    if dtype == torch.float16:
        np.testing.assert_allclose(result_last, expected, rtol=1e-3, atol=1e-3)
    else:
        np.testing.assert_allclose(result_last, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("channels", "pixels", "dtype", "linux", "split"),
    [
        (3, 4096, np.uint8, False, True),
        (3, 2048, np.float32, False, False),
        (2, 6144, np.uint8, True, True),
        (4, 4096, np.uint8, True, False),
        (3, 6144, np.float32, True, False),
        (3, 8192, np.float32, True, True),
        (5, 9216, np.uint8, False, True),
        (5, 8192, np.uint8, False, False),
        (9, 20_480, np.uint8, True, True),
        (9, 16_384, np.uint8, True, False),
        (5, 32_768, np.float16, True, True),
        (5, 16_384, np.float16, True, False),
    ],
)
def test_dense_tensor_layout_split_thresholds(
    monkeypatch: pytest.MonkeyPatch, channels: int, pixels: int, dtype: type, linux: bool, split: bool
) -> None:
    import albucore.tensor_bridge as bridge

    monkeypatch.setattr(bridge, "_MACOS_ARM64", not linux)
    monkeypatch.setattr(bridge, "_LINUX_X86_64", linux)
    rng = np.random.default_rng(0)
    array = rng.integers(0, 100, (pixels // 64, 64, channels)).astype(dtype)

    assert (bridge._plane_route(array, channels) is bridge._split_channel_last) is split
    result = bridge.numpy_to_tensor_layout(array, "CHW", contiguous=True)
    np.testing.assert_array_equal(result.numpy(), np.ascontiguousarray(array.transpose(2, 0, 1)))


_ORIENTATIONS = {
    "vflip": lambda array: array[::-1],
    "hflip": lambda array: array[:, ::-1],
    "rot90": lambda array: np.rot90(array),
    "transpose": lambda array: array.swapaxes(0, 1),
    "crop": lambda array: array[1:-1, 1:-1],
}


@pytest.mark.parametrize(
    ("linux", "view", "dtype", "channels", "size", "route"),
    [
        (True, "crop", np.uint8, 3, 100, None),
        (True, "crop", np.uint8, 3, 225, "_split_channel_last"),
        (True, "crop", np.uint8, 3, 224, "_copy_then_split"),
        (True, "crop", np.uint8, 3, 448, "_split_into_aligned_planes"),
        (True, "hflip", np.float32, 3, 448, None),
        (True, "vflip", np.float32, 3, 448, None),
        (True, "hflip", np.float16, 3, 448, None),
        (True, "crop", np.float32, 9, 448, "_split_channel_last"),
        (True, "transpose", np.uint8, 3, 225, "_transpose_channel_planes"),
        (True, "transpose", np.uint8, 3, 512, "_copy_then_split"),
        (True, "rot90", np.float32, 3, 224, None),
        (True, "rot90", np.float32, 9, 448, "_transpose_channel_planes"),
        (False, "crop", np.uint8, 3, 64, None),
        (False, "crop", np.uint8, 3, 100, "_split_channel_last"),
        (False, "hflip", np.float32, 4, 225, "_split_channel_last"),
        (False, "transpose", np.uint8, 3, 225, "_transpose_channel_planes"),
        (False, "transpose", np.uint8, 3, 512, "_copy_then_split"),
        (False, "transpose", np.uint8, 2, 512, "_transpose_channel_planes"),
        (False, "rot90", np.float32, 3, 225, None),
        (False, "rot90", np.uint8, 9, 225, "_transpose_channel_planes"),
    ],
)
def test_strided_tensor_layout_routes(
    monkeypatch: pytest.MonkeyPatch, linux: bool, view: str, dtype: type, channels: int, size: int, route: str | None
) -> None:
    import albucore.tensor_bridge as bridge

    monkeypatch.setattr(bridge, "_MACOS_ARM64", not linux)
    monkeypatch.setattr(bridge, "_LINUX_X86_64", linux)
    rng = np.random.default_rng(1)
    side = size + 2 if view == "crop" else size
    array = _ORIENTATIONS[view](rng.integers(0, 100, (side, side, channels)).astype(dtype))

    selected = bridge._plane_route(array, channels)

    assert (selected.__name__ if selected else None) == route
    result = bridge.numpy_to_tensor_layout(array, "CHW", contiguous=True)
    assert result.is_contiguous()
    np.testing.assert_array_equal(result.numpy(), np.ascontiguousarray(array.transpose(2, 0, 1)))


@pytest.mark.parametrize("layout", ["NCHW", "CDHW"])
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [3, 9])
def test_transposed_plane_route_handles_leading_axes(layout: str, dtype: type, channels: int) -> None:
    import albucore.tensor_bridge as bridge

    rng = np.random.default_rng(2)
    array = rng.integers(0, 100, (2, 37, 41, channels)).astype(dtype)[:, ::-1].swapaxes(1, 2)
    axes = bridge._CHANNEL_LAST_TO_TENSOR[layout]

    result = bridge._transpose_channel_planes(array, array.transpose(axes).shape, batched=layout == "NCHW")

    np.testing.assert_array_equal(result, array.transpose(axes))


@pytest.mark.parametrize("op", ["remap", "warp_affine", "warp_perspective"])
@pytest.mark.parametrize("border_mode", [cv2.BORDER_CONSTANT, cv2.BORDER_TRANSPARENT])
@pytest.mark.parametrize("dst_kind", ["channels_last", "strided", "chw"])
def test_dispatch_tensor_image_skips_stack_when_dst_written(
    op: str,
    border_mode: int,
    dst_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import albucore.tensor_bridge as bridge
    from albucore.geometric import remap, warp_affine, warp_perspective

    rng = np.random.default_rng(337)
    layout = "CHW" if dst_kind == "chw" else "NCHW"
    shape = (3, 12, 16) if dst_kind == "chw" else (4, 3, 12, 16)
    img_np = rng.integers(0, 256, shape, dtype=np.uint8)
    img = torch.from_numpy(img_np.copy()).to(memory_format=torch.channels_last if layout == "NCHW" else torch.contiguous_format)

    if op == "remap" and dst_kind != "channels_last":
        pytest.skip("cv2.remap requires HWC-contiguous dst storage")
    if dst_kind == "strided":
        backing = torch.full((4, 3, 12, 32), 55, dtype=torch.uint8)
        dst = backing[..., ::2]
    elif dst_kind == "chw":
        dst = torch.full(shape, 55, dtype=torch.uint8)
    else:
        dst = torch.full(shape, 55, dtype=torch.uint8).to(memory_format=torch.channels_last)

    expected_dst = dst.clone()

    def fail_stack(*args: Any, **kwargs: Any) -> np.ndarray:
        msg = "np.stack should be skipped when dst is written through"
        raise AssertionError(msg)

    if op == "remap":
        gy, gx = np.meshgrid(np.arange(12, dtype=np.float32), np.arange(16, dtype=np.float32), indexing="ij")
        map_x = gx + np.float32(2.5)
        map_y = gy - np.float32(1.5)
        expected = remap(img.clone(), map_x, map_y, cv2.INTER_NEAREST, border_mode=border_mode, dst=expected_dst, layout=layout)
        monkeypatch.setattr(bridge.np, "stack", fail_stack)
        result = remap(img, map_x, map_y, cv2.INTER_NEAREST, border_mode=border_mode, dst=dst, layout=layout)
    elif op == "warp_affine":
        m = np.array([[1.0, 0.0, 2.5], [0.0, 1.0, 1.5]], dtype=np.float32)
        expected = warp_affine(img.clone(), m, (16, 12), cv2.INTER_NEAREST, border_mode=border_mode, dst=expected_dst, layout=layout)
        monkeypatch.setattr(bridge.np, "stack", fail_stack)
        result = warp_affine(img, m, (16, 12), cv2.INTER_NEAREST, border_mode=border_mode, dst=dst, layout=layout)
    else:
        m = np.array([[1.0, 0.0, 2.5], [0.0, 1.0, 1.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        expected = warp_perspective(img.clone(), m, (16, 12), cv2.INTER_NEAREST, border_mode=border_mode, dst=expected_dst, layout=layout)
        monkeypatch.setattr(bridge.np, "stack", fail_stack)
        result = warp_perspective(img, m, (16, 12), cv2.INTER_NEAREST, border_mode=border_mode, dst=dst, layout=layout)

    assert result is dst
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_dispatch_tensor_image_empty_batch_with_dst(monkeypatch: pytest.MonkeyPatch) -> None:
    import albucore.tensor_bridge as bridge

    img = torch.empty((0, 3, 12, 16), dtype=torch.uint8)
    dst = torch.empty((0, 3, 12, 16), dtype=torch.uint8)
    dst_view = bridge.tensor_to_numpy_channel_last(dst, "NCHW")

    def fail_stack(*args: Any, **kwargs: Any) -> np.ndarray:
        msg = "np.stack should not run on empty batch"
        raise AssertionError(msg)

    monkeypatch.setattr(bridge.np, "stack", fail_stack)
    result = bridge.dispatch_tensor_image(img, "NCHW", lambda arr, dst=None: dst, dst=dst_view)
    assert result is img
