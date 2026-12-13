"""OpenCV differential coverage for the six dtype-preserving image kernels."""

import platform
import sys

import cv2
import numpy as np
import pytest

import albucore as core

KERNEL = np.array([[0, -0.25, 0], [-0.25, 2, -0.25], [0, -0.25, 0]], dtype=np.float32)
ELEMENT = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
MATRIX = np.array([[1.125, 0.125, 0], [0, 0.875, 0.125], [-0.125, 0.25, 1]], dtype=np.float32)
OPERATIONS = {
    "box_blur": lambda image: core.box_blur(image, 3),
    "erode": lambda image: core.erode(image, ELEMENT),
    "dilate": lambda image: core.dilate(image, ELEMENT),
    "convolve": lambda image: core.convolve(image, KERNEL),
    "linear_transformation_rgb": lambda image: core.linear_transformation_rgb(image, MATRIX),
    "unsharp_mask": lambda image: core.unsharp_mask(image, 3, 1.0, 0.5, 10),
}


def _reference(image: np.ndarray, name: str, *, threshold: int = 10) -> np.ndarray:
    original_dtype = image.dtype
    working = image.astype(np.float32, order="C") if image.dtype == np.float16 else image.copy(order="C")
    if name == "box_blur":
        result = cv2.blur(working, (3, 3))
    elif name in {"erode", "dilate"}:
        result = getattr(cv2, name)(working, ELEMENT)
    elif name == "convolve":
        result = cv2.filter2D(working, -1, KERNEL)
    elif name == "linear_transformation_rgb":
        packed = working.reshape(-1, working.shape[-2], working.shape[-1])
        result = cv2.transform(packed, MATRIX)
    else:
        blurred = cv2.GaussianBlur(working, (3, 3), sigmaX=1.0).reshape(working.shape)
        result = cv2.addWeighted(working, 1.5, blurred, -0.5, 0).reshape(working.shape)
        if working.dtype == np.float32:
            result = np.clip(result, 0, 1)
        if threshold > 0:
            difference = cv2.absdiff(working, blurred).reshape(working.shape)
            cutoff = threshold if original_dtype == np.uint8 else threshold / 255.0
            result = np.where(difference > cutoff, result, working)
    result = result.reshape(image.shape)
    if name in {"convolve", "linear_transformation_rgb"}:
        result = np.clip(result, 0, 255 if original_dtype == np.uint8 else 1)
    return result.astype(original_dtype)


def _source(dtype: type[np.generic], channels: int, layout: str) -> np.ndarray:
    values = np.random.default_rng(137).random((13, 17, channels), dtype=np.float32)
    image = (values * 255).astype(dtype) if dtype == np.uint8 else (values * 1.5 - 0.25).astype(dtype)
    if layout == "fortran":
        image = np.asfortranarray(image)
    elif layout == "strided":
        image = image[:, ::2]
    elif layout == "negative":
        image = image[:, ::-1]
    elif layout == "readonly":
        image.flags.writeable = False
    return image


@pytest.mark.parametrize(
    ("name", "channels"),
    [
        (name, channels)
        for name in OPERATIONS
        for channels in ((3,) if name == "linear_transformation_rgb" else (1, 3, 9))
    ],
)
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("layout", ["contiguous", "fortran", "strided", "negative", "readonly"])
def test_kernels_match_opencv_without_input_writes(
    name: str, channels: int, dtype: type[np.generic], layout: str
) -> None:
    image = _source(dtype, channels, layout)
    original = image.tobytes()
    expected = _reference(image, name)

    actual = OPERATIONS[name](image)

    unsigned = {np.dtype(np.uint8): np.uint8, np.dtype(np.float16): np.uint16, np.dtype(np.float32): np.uint32}[
        image.dtype
    ]
    np.testing.assert_array_equal(actual.view(unsigned), expected.view(unsigned))
    assert actual.dtype == image.dtype
    assert actual.shape == image.shape
    assert actual.flags.writeable
    assert not np.shares_memory(actual, image)
    assert image.tobytes() == original


@pytest.mark.parametrize("operation", ["erode", "dilate"])
@pytest.mark.parametrize("kernel_kind", ["one_pixel", "center_only"])
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "negative", "readonly"])
def test_identity_morphology_kernel_returns_an_independent_copy(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    kernel_kind: str,
    dtype: type[np.generic],
    layout: str,
) -> None:
    image = _source(dtype, 3, "contiguous")
    if layout == "strided":
        image = image[:, ::2]
    elif layout == "negative":
        image = image[:, ::-1]
    elif layout == "readonly":
        image.flags.writeable = False
    original = image.tobytes()
    kernel = np.ones((1, 1), dtype=np.uint8)
    if kernel_kind == "center_only":
        kernel = np.zeros((3, 3), dtype=np.uint8)
        kernel[1, 1] = 1

    def fail_filter(*args: object, **kwargs: object) -> None:
        pytest.fail("identity kernel called OpenCV")

    monkeypatch.setattr(cv2, operation, fail_filter)

    result = getattr(core, operation)(image, kernel)

    unsigned = {np.dtype(np.uint8): np.uint8, np.dtype(np.float16): np.uint16, np.dtype(np.float32): np.uint32}[
        image.dtype
    ]
    np.testing.assert_array_equal(result.view(unsigned), image.copy(order="C").view(unsigned))
    assert result.dtype == image.dtype
    assert result.shape == image.shape
    assert result.flags.writeable
    assert not np.shares_memory(result, image)
    assert image.tobytes() == original


@pytest.mark.parametrize("operation", ["erode", "dilate"])
@pytest.mark.parametrize("kernel_kind", ["zero_pixel", "off_center", "two_pixels"])
def test_non_identity_morphology_kernels_still_use_opencv(operation: str, kernel_kind: str) -> None:
    image = _source(np.uint8, 3, "contiguous")
    kernel = np.zeros((3, 3), dtype=np.uint8)
    if kernel_kind == "zero_pixel":
        kernel = np.zeros((1, 1), dtype=np.uint8)
    elif kernel_kind == "off_center":
        kernel[0, 1] = 1
    else:
        kernel[1, 1] = kernel[0, 1] = 1

    actual = getattr(core, operation)(image, kernel)

    np.testing.assert_array_equal(actual, getattr(cv2, operation)(image, kernel))


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("layout", ["contiguous", "fortran", "negative", "readonly"])
def test_rgb_batch_matches_packed_opencv_transform(dtype: type[np.generic], layout: str) -> None:
    image = _source(dtype, 3, layout)
    batch = np.stack((image, image[:, ::-1]))
    if layout == "fortran":
        batch = np.asfortranarray(batch)
    elif layout == "negative":
        batch = batch[:, :, ::-1]
    batch.flags.writeable = False
    original = batch.tobytes()

    actual = core.linear_transformation_rgb(batch, MATRIX)

    # One OpenCV call preserves SIMD/tail rounding across packed batch items.
    expected = _reference(batch, "linear_transformation_rgb")
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == batch.dtype
    assert batch.tobytes() == original


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 9])
def test_convolve_uses_independent_channel_kernels(dtype: type[np.generic], channels: int) -> None:
    image = _source(dtype, channels, "readonly")
    kernels = np.stack([KERNEL * (channel + 1) / channels for channel in range(channels)])
    working = image.astype(np.float32) if dtype == np.float16 else image.copy()
    expected = np.stack(
        [cv2.filter2D(working[..., channel], -1, kernel) for channel, kernel in enumerate(kernels)], axis=-1
    )
    expected = np.clip(expected, 0, 255 if dtype == np.uint8 else 1).astype(dtype)

    actual = core.convolve(image, kernels)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == image.dtype


@pytest.mark.parametrize("channels", [3, 9])
@pytest.mark.parametrize("kernel_size", [7, 15])
def test_convolve_uses_separable_opencv_for_large_float32_blurs(
    monkeypatch: pytest.MonkeyPatch,
    channels: int,
    kernel_size: int,
) -> None:
    if not (
        (sys.platform == "linux" and platform.machine() == "x86_64")
        or (sys.platform == "darwin" and platform.machine() == "arm64")
    ):
        pytest.skip("separable route is benchmarked on Linux x86-64 and macOS ARM64")
    image = np.random.default_rng(251121).random((480, 640, channels), dtype=np.float32)
    image.flags.writeable = False
    vector = cv2.getGaussianKernel(kernel_size, 0, cv2.CV_32F).reshape(-1)
    kernel = np.outer(vector, vector)
    expected = np.clip(cv2.filter2D(image, -1, kernel), 0, 1)

    def fail_filter2d(*args: object, **kwargs: object) -> None:
        pytest.fail("separable Gaussian kernel used filter2D")

    monkeypatch.setattr(cv2, "filter2D", fail_filter2d)

    actual = core.convolve(image, kernel)

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    assert actual.dtype == image.dtype
    assert actual.shape == image.shape
    assert not np.shares_memory(actual, image)


def test_convolve_keeps_filter2d_for_unprofitable_separable_region(monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.random.default_rng(251121).random((240, 320, 3), dtype=np.float32)
    vector = cv2.getGaussianKernel(7, 0, cv2.CV_32F).reshape(-1)
    kernel = np.outer(vector, vector)
    expected = np.clip(cv2.filter2D(image, -1, kernel), 0, 1)

    def fail_separable_filter(*args: object, **kwargs: object) -> None:
        pytest.fail("small k=7 convolution used sepFilter2D")

    monkeypatch.setattr(cv2, "sepFilter2D", fail_separable_filter)

    actual = core.convolve(image, kernel)

    np.testing.assert_array_equal(actual, expected)


def test_convolve_rejects_nonseparable_kernel_before_scanning_image(monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.random.default_rng(251121).random((240, 320, 3), dtype=np.float32)
    kernel = np.random.default_rng(251121).random((7, 7), dtype=np.float32)
    kernel /= kernel.sum()
    expected = np.clip(cv2.filter2D(image, -1, kernel), 0, 1)

    def fail_check_range(*args: object, **kwargs: object) -> None:
        pytest.fail("nonseparable kernel scanned the input")

    monkeypatch.setattr(cv2, "checkRange", fail_check_range)

    actual = core.convolve(image, kernel)

    np.testing.assert_array_equal(actual, expected)


def test_convolve_keeps_filter2d_for_nonfinite_separable_input(monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.random.default_rng(251121).random((240, 320, 3), dtype=np.float32)
    image[0, 0, 0] = np.nan
    image.flags.writeable = False
    vector = cv2.getGaussianKernel(15, 0, cv2.CV_32F).reshape(-1)
    kernel = np.outer(vector, vector)
    expected = np.clip(cv2.filter2D(image, -1, kernel), 0, 1)

    def fail_separable_filter(*args: object, **kwargs: object) -> None:
        pytest.fail("non-finite convolution input used sepFilter2D")

    monkeypatch.setattr(cv2, "sepFilter2D", fail_separable_filter)

    actual = core.convolve(image, kernel)

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("threshold", [0, 137, 255])
def test_unsharp_threshold_selects_between_clipped_candidate_and_original(
    dtype: type[np.generic], threshold: int
) -> None:
    image = _source(dtype, 9, "readonly")

    actual = core.unsharp_mask(image, 3, 1.0, 0.5, threshold)

    np.testing.assert_array_equal(actual, _reference(image, "unsharp_mask", threshold=threshold))
    assert actual.dtype == image.dtype


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [3, 4])
def test_unsharp_positive_threshold_applies_to_every_channel(dtype: type[np.generic], channels: int) -> None:
    image = np.full((9, 11, channels), 100, dtype=np.float32)
    image[4, 5] = 102
    if dtype != np.uint8:
        image /= 255
    image = image.astype(dtype)
    image.flags.writeable = False

    actual = core.unsharp_mask(image, 3, 1.0, 0.5, 10)

    np.testing.assert_array_equal(actual, image)


@pytest.mark.parametrize(
    ("name", "channels"),
    [
        ("convolve", 3),
        ("unsharp_mask", 1),
        ("unsharp_mask", 2),
        ("unsharp_mask", 9),
    ],
)
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_floating_filters_preserve_nonfinite_and_signed_zero_bits(
    name: str, channels: int, dtype: type[np.generic]
) -> None:
    image = _source(dtype, channels, "contiguous")
    image.flat[:4] = [np.nan, np.inf, -np.inf, -0.0]
    image.flags.writeable = False
    original = image.tobytes()

    with np.errstate(all="ignore"):
        expected = _reference(image, name)
        actual = OPERATIONS[name](image)

    unsigned = np.uint16 if dtype == np.float16 else np.uint32
    np.testing.assert_array_equal(actual.view(unsigned), expected.view(unsigned))
    assert image.tobytes() == original
    assert not np.shares_memory(actual, image)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("ksize", [1, 3, 15])
def test_convolve_matches_inplace_opencv_on_unaligned_inputs(dtype: type[np.generic], ksize: int) -> None:
    shape = (13, 17, 3)
    storage = bytearray(np.prod(shape) * np.dtype(dtype).itemsize + 1)
    image = np.ndarray(shape, dtype=dtype, buffer=storage, offset=1)
    image[...] = _source(dtype, 3, "contiguous")
    image.flags.writeable = False
    original = image.tobytes()
    working = image.astype(np.float32, order="C") if dtype == np.float16 else image.copy(order="C")
    kernel = np.full((ksize, ksize), 1 / (ksize * ksize), dtype=np.float32)
    cv2.filter2D(working, -1, kernel, dst=working)
    np.clip(working, 0, 255 if dtype == np.uint8 else 1, out=working)
    actual = core.convolve(image, kernel)

    expected = working.astype(dtype)
    unsigned = {np.uint8: np.uint8, np.float16: np.uint16, np.float32: np.uint32}[dtype]
    np.testing.assert_array_equal(actual.view(unsigned), expected.view(unsigned))
    assert image.tobytes() == original
    assert not np.shares_memory(actual, image)


@pytest.mark.parametrize("channels", [2, 9])
@pytest.mark.parametrize("threshold", [1, 10, 137, 255])
def test_unsharp_selection_near_threshold(channels: int, threshold: int) -> None:
    image = np.zeros((5, 7, channels), dtype=np.float32)
    gaussian = cv2.getGaussianKernel(3, 1.0, cv2.CV_32F)
    center = np.float32((threshold / 255) / (1 - gaussian[1, 0] ** 2))
    image[2, 3] = center
    image[2, 3, 0] = np.nextafter(center, np.float32(-np.inf))
    image[2, 3, -1] = np.nextafter(center, np.float32(np.inf))
    image.flags.writeable = False

    actual = core.unsharp_mask(image, 3, 1.0, 0.5, threshold)

    expected = _reference(image, "unsharp_mask", threshold=threshold)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 9])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "negative", "readonly"])
def test_box_blur_ksize_one_returns_independent_copy(
    monkeypatch: pytest.MonkeyPatch,
    dtype: type[np.generic],
    channels: int,
    layout: str,
) -> None:
    image = _source(dtype, channels, "contiguous")
    if dtype != np.uint8:
        image[0, 0, 0] = dtype(-0.0)
        image[0, 1, 0] = dtype(np.inf)
        image[1, 0, 0] = dtype(-np.inf)
    if layout == "strided":
        image = image[:, ::2]
    elif layout == "negative":
        image = image[:, ::-1]
    elif layout == "readonly":
        image.flags.writeable = False
    original = image.tobytes()

    def fail_blur(*args: object, **kwargs: object) -> None:
        pytest.fail("ksize=1 box_blur called OpenCV")

    monkeypatch.setattr(cv2, "blur", fail_blur)

    result = core.box_blur(image, 1)

    unsigned = {np.dtype(np.uint8): np.uint8, np.dtype(np.float16): np.uint16, np.dtype(np.float32): np.uint32}[
        image.dtype
    ]
    np.testing.assert_array_equal(result.view(unsigned), image.copy(order="C").view(unsigned))
    assert result.dtype == image.dtype
    assert result.shape == image.shape
    assert result.flags.c_contiguous
    assert result.flags.writeable
    assert not np.shares_memory(result, image)
    assert image.tobytes() == original


@pytest.mark.parametrize("operation", ["erode", "dilate"])
@pytest.mark.parametrize("channels", [1, 3, 9])
@pytest.mark.parametrize("kernel_kind", ["ones", "cross", "sparse_corner", "all_zeros"])
@pytest.mark.parametrize("sign_mode", ["nonnegative", "mixed_sign", "negative_zero"])
def test_morphology_float16_nonnegative_matches_float32_bits(
    operation: str,
    channels: int,
    kernel_kind: str,
    sign_mode: str,
) -> None:
    rng = np.random.default_rng(340)
    image = rng.uniform(0.0, 4.0, (11, 13, channels)).astype(np.float16)
    image[0, 0, 0] = np.float16(0.0)
    image[0, 1, 0] = np.array([0x0001], dtype=np.uint16).view(np.float16)[0]  # smallest subnormal
    image[1, 0, 0] = np.float16(np.inf)
    if sign_mode == "mixed_sign":
        image[2, 2, 0] = np.float16(-0.5)
    elif sign_mode == "negative_zero":
        image[2, 2, 0] = np.float16(-0.0)

    if kernel_kind == "ones":
        kernel = np.ones((3, 3), dtype=np.uint8)
    elif kernel_kind == "cross":
        kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    elif kernel_kind == "sparse_corner":
        kernel = np.zeros((3, 3), dtype=np.uint8)
        kernel[0, 0] = 1
    else:
        kernel = np.zeros((3, 3), dtype=np.uint8)

    expected = getattr(core, operation)(image.astype(np.float32), kernel).astype(np.float16)
    actual = getattr(core, operation)(image, kernel)

    assert actual.dtype == np.float16
    assert actual.shape == image.shape
    assert actual.flags.c_contiguous
    assert actual.flags.writeable
    assert not np.shares_memory(actual, image)
    np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))


@pytest.mark.parametrize("channels", [3, 9])
@pytest.mark.parametrize("readonly", [False, True])
def test_convolve_per_channel_float32_contiguous_preserves_input(channels: int, readonly: bool) -> None:
    rng = np.random.default_rng(322)
    image = rng.uniform(0.0, 1.0, (16, 20, channels)).astype(np.float32)
    if readonly:
        image.flags.writeable = False
    snapshot = image.copy()
    kernels = rng.uniform(-0.2, 0.4, (channels, 3, 3)).astype(np.float32)

    result = core.convolve(image, kernels)

    np.testing.assert_array_equal(image, snapshot)
    assert result.flags.writeable
    assert not np.shares_memory(result, image)
    expected = np.stack(
        [np.clip(cv2.filter2D(snapshot[..., ch], ddepth=-1, kernel=kernels[ch]), 0.0, 1.0) for ch in range(channels)],
        axis=-1,
    )
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-6)


def test_unsharp_mask_uint8_cmp_le_and_float32_inf_parity() -> None:
    rng = np.random.default_rng(3220)
    u8 = rng.integers(0, 256, (16, 20, 3), dtype=np.uint8)
    blurred_u8 = cv2.GaussianBlur(u8, (5, 5), sigmaX=1.0)
    sharpened_u8 = cv2.addWeighted(u8, 1.5, blurred_u8, -0.5, 0)
    gt_mask = cv2.compare(cv2.absdiff(u8, blurred_u8), np.array(10, dtype=np.uint8), cv2.CMP_GT)
    np.bitwise_not(gt_mask, out=gt_mask)
    cv2.copyTo(u8, gt_mask, sharpened_u8)

    np.testing.assert_array_equal(core.unsharp_mask(u8, ksize=5, sigma=1.0, alpha=0.5, threshold=10), sharpened_u8)

    f32 = rng.uniform(0.0, 1.0, (16, 20, 3)).astype(np.float32)
    f32[4, 5, 0] = np.inf
    result_f32 = core.unsharp_mask(f32, ksize=5, sigma=1.0, alpha=0.5, threshold=10)
    assert np.isinf(result_f32[4, 5, 0])


@pytest.mark.parametrize("channels", [2, 9])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "readonly"])
def test_median_blur_uint8_k7_bounded_scratch(channels: int, layout: str) -> None:
    rng = np.random.default_rng(3221)
    base = rng.integers(0, 256, (24, 32, channels), dtype=np.uint8)
    if layout == "strided":
        image = base[::2, ::2, :]
    elif layout == "readonly":
        image = base.copy()
        image.flags.writeable = False
    else:
        image = base

    result = core.median_blur(image, ksize=7)
    expected = np.stack([cv2.medianBlur(image[..., ch], 7) for ch in range(channels)], axis=-1)

    assert result.dtype == np.uint8
    assert result.flags.c_contiguous
    assert result.flags.writeable
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("channels", [3, 9])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "readonly"])
def test_equalize_uint8_cv_unmasked_routes(channels: int, layout: str) -> None:
    rng = np.random.default_rng(3222)
    base = rng.integers(0, 256, (24, 32, channels), dtype=np.uint8)
    if layout == "strided":
        image = base[::2, ::2, :]
    elif layout == "readonly":
        image = base.copy()
        image.flags.writeable = False
    else:
        image = base

    result = core.equalize_uint8(image, mode="cv")
    expected = np.stack([cv2.equalizeHist(image[..., ch]) for ch in range(channels)], axis=-1)

    assert result.dtype == np.uint8
    assert result.flags.writeable
    np.testing.assert_array_equal(result, expected)
