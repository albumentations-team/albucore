# Upstream tracking

Code that exists only because OpenCV, NumKong, StringZilla or PyTorch lacks a feature or gets something wrong. Each row names the upstream Issue/PR and the condition under which the glue is deleted. The same fact sits in a `# upstream: <owner/repo>#<n> (<state>): <remove when ...>` comment at the glue site; grep `upstream:` to list them.

Audited 2026-12-14 against OpenCV 5.1.0 (2026-11-06), NumKong 7.8.7 (2026-10-31), StringZilla 5.3.2 (2026-10-25) and PyTorch 2.15.0 (2026-10-28). "Unreleased on main" means the fix is merged or closed upstream but not in the latest release. Delete the glue and its tests, the row and the comment only when every declared minimum version (OpenCV `>=5.1.0.95` in `pyproject.toml`, and the NumKong and StringZilla minimums) contains the fix. Otherwise raise the minimum in the same change, or keep the glue behind a version check. "When a release ships" in a comment means this rule.

## OpenCV

| Glue | Upstream | What upstream must ship | Remove when |
| --- | --- | --- | --- |
| `geometric._border_value_for_cv2` (only its `None` return for per-channel values above 4), `_apply_in_chunks`, `_warp_affine_chunked` | [#22283](https://github.com/opencv/opencv/issues/22283) open, [PR #30658](https://github.com/opencv/opencv/pull/30658) open | Per-channel `borderValue` above 4 channels in warps | First release after 5.1.0 that contains #30658. Kept: the scalar and length normalization, `_border_value_for_chunks` (transparent-border short-circuit; only its `None` result goes), and chunking above `_MAX_OPENCV_CHANNELS` |
| `utils.maybe_process_in_chunks` (public export) | [#22283](https://github.com/opencv/opencv/issues/22283), [#26962](https://github.com/opencv/opencv/issues/26962) and [PR #31026](https://github.com/opencv/opencv/pull/31026) cover only some callers | Warp and remap callers: #30658 and #30652. Resize `INTER_AREA` downscale above 4 channels: #31026 | The helper stays: filter, median, resize channel-limit callers and the `albucore.maybe_process_in_chunks` export have no upstream fix. Remove a caller when its own fix is in every declared minimum |
| `geometric._INTERP_NEEDS_CHUNK`, `_REMAP_INTERP_NEEDS_CHUNK`, chunked resize/remap | [#26962](https://github.com/opencv/opencv/issues/26962) open, [PR #30652](https://github.com/opencv/opencv/pull/30652) open | Cubic and Lanczos warps above 4 channels | First release after 5.1.0 that contains #30652. The `INTER_LINEAR_EXACT` entry stays: [#26961](https://github.com/opencv/opencv/issues/26961) closed with [PR #31456](https://github.com/opencv/opencv/pull/31456), which documents that warps do not support `_EXACT` flags |
| `geometric._warp_nearest_view_dtype`, `_warp_nearest_kernel` (ARM uint16 widening) | [#30459](https://github.com/opencv/opencv/issues/30459) open, [PR #30470](https://github.com/opencv/opencv/pull/30470) open (other contributor) | One pixel-selection rule for `INTER_NEAREST` across types and channel counts. The `warpPerspective` half ([PR #31527](https://github.com/opencv/opencv/pull/31527), fixes #31526) merged 2026-12-11 on 5.x | First release after 5.1.0 that contains #30470; `warpPerspective` alone is unreleased on main until the first release after 5.1.0 |
| `cv2.ipp.setUseIPP(False)` toggle in `geometric._warp_nearest_kernel` | [#30966](https://github.com/opencv/opencv/issues/30966) closed, [PR #30967](https://github.com/opencv/opencv/pull/30967) merged 2026-11-20 on 5.x | IPP nearest tie rounding of CV_32FC1 perspective | Unreleased on main: first release after 5.1.0 that contains #30967 |
| `geometric.resize` float16 widening and `_resize_float16_nearest` | [#30216](https://github.com/opencv/opencv/issues/30216) open, [PR #30397](https://github.com/opencv/opencv/pull/30397) open (also [PR #30653](https://github.com/opencv/opencv/pull/30653) open: CV_16F warp interpolation, depends on #30652) | CV_16F `resize` | First release that contains #30397 |
| `filtering._morphology_float16_nonnegative` | [#30359](https://github.com/opencv/opencv/issues/30359) open, [PR #30360](https://github.com/opencv/opencv/pull/30360) open (4.x port [PR #31221](https://github.com/opencv/opencv/pull/31221) open) | CV_16F erode and dilate | First release that contains #30360 |
| `ops_misc._median_blur_float16_single_channel_5`, `_median_blur_float16_nonnegative`, `_median_blur_tensor_planes` | [#30217](https://github.com/opencv/opencv/issues/30217) open, [PR #30295](https://github.com/opencv/opencv/pull/30295) open (ksize 3 and 5) | CV_16F `medianBlur` | First release that contains #30295 |
| `stats._FLOAT16_OPENCV_STATS_MAX_CHANNELS` and the float16 `meanStdDev` routes | [#30964](https://github.com/opencv/opencv/issues/30964) open; [PR #30965](https://github.com/opencv/opencv/pull/30965) closed 2026-12-11, rejected for performance, new approach pending | Zero deviation for constant CV_16F images | First release that fixes #30964; then re-measure the float16 statistics routes |
| `arithmetic._opencv_float16_c9_multiply_vector` (broadcast of per-channel controls) | [#30969](https://github.com/opencv/opencv/issues/30969) open, [PR #30970](https://github.com/opencv/opencv/pull/30970) open | Vectorized compact per-channel broadcasts | First release that contains #30970 |
| `convert._convert_float_to_uint8` float32 widening for `abs(scale) > 65504` | [#31625](https://github.com/opencv/opencv/issues/31625) open, [draft PR #31628](https://github.com/opencv/opencv/pull/31628) | Scalars beyond the CV_16F range stay out of half-precision ops | First release that contains #31628 |
| `geometric.resize` per-channel-count routes (`_resize_numpy`, uint8 linear above 4 channels) | [#31627](https://github.com/opencv/opencv/issues/31627) open, no PR of its own; the fix is [PR #31547](https://github.com/opencv/opencv/pull/31547) open (Carotene 7-bit weights, refs #28495) | uint8 `INTER_LINEAR` upscale accuracy for 1 and 4 channels with `cv2.setNumThreads(0)` | First release that contains #31547; then re-measure the routes |
| `geometric.resize` chunked `INTER_AREA` downscale above 4 channels | [PR #31026](https://github.com/opencv/opencv/pull/31026) merged 2026-11-27 on 5.x (forward-port of 4.x [PR #29691](https://github.com/opencv/opencv/pull/29691)); no Issue | Fractional `INTER_AREA` for more than 4 channels | Unreleased on main: first release after 5.1.0 that contains #31026, after confirming the chunking was only for that case |

## NumKong

| Glue | Upstream | What upstream must ship | Remove when |
| --- | --- | --- | --- |
| `stats._mean_std_per_channel_numkong` per-channel loop, `stats._uint8_tensor_channel_sums` per-plane loop | [#311](https://github.com/ashvardanian/NumKong/issues/311) closed 2026-12-09 | Axis-aware `moments` and `minmax` | Unreleased on main: first release after 7.8.7 that contains it, then re-benchmark the axis call against the loops and delete the loser |
| `convert._quantize_uint8_numkong` | [#315](https://github.com/ashvardanian/NumKong/issues/315) open; [PR #376](https://github.com/ashvardanian/NumKong/pull/376) closed 2026-11-14, no open PR | Fused mixed-dtype broadcast affine | First release that ships it and beats the current route |
| Strided float casts in `_float_cast.py` | [#404](https://github.com/ashvardanian/NumKong/issues/404) open, [PR #405](https://github.com/ashvardanian/NumKong/pull/405) open | Accelerated strided FP16/FP32 casts | First release that contains #405. No `# upstream:` comment in `_float_cast.py` yet |
| Truncating casts (`astype` float to integer) | [#377](https://github.com/ashvardanian/NumKong/issues/377) open, [PR #383](https://github.com/ashvardanian/NumKong/pull/383) open | Truncation mode for `nk.astype` | First release that contains #383. No `# upstream:` comment in `_float_cast.py` yet |
| `stats._NUMKONG_MOMENTS_RELATIVE_VARIANCE_FLOOR` and the float16 moments fallbacks | [#426](https://github.com/ashvardanian/NumKong/issues/426) open, [PR #428](https://github.com/ashvardanian/NumKong/pull/428) open | Opt-in float64 accumulation for float16 moments | First release that contains #428 |
| `raise RuntimeError("nk.* returned None")` guards and the `cast` beside them in `arithmetic.py` (4 sites) and `weighted.py` | [#432](https://github.com/ashvardanian/NumKong/issues/432) open, [draft PR #433](https://github.com/ashvardanian/NumKong/pull/433) | Element-wise stubs return `Tensor` without `out` | First release that contains #433 |

## StringZilla

| Glue | Upstream | What upstream must ship | Remove when |
| --- | --- | --- | --- |
| `lut.py` memoryview wrapping | [#367](https://github.com/ashvardanian/StringZilla/issues/367) closed 2026-12-12 by [PR #368](https://github.com/ashvardanian/StringZilla/pull/368) merged 2026-12-05; [#354](https://github.com/ashvardanian/StringZilla/issues/354) closed 2026-11-14, [PR #355](https://github.com/ashvardanian/StringZilla/pull/355) closed (partial stubs only); [PR #353](https://github.com/ashvardanian/StringZilla/pull/353) merged 2026-10-18 | Row-strided translate between byte memoryviews (#368); Python stubs for buffer translation (#354, not fully shipped); translate into caller-owned buffers (#353, in 5.3.2) | #368 is unreleased on main: first release after 5.3.2 that contains it. #353 is already released. Stubs: when a release ships complete stubs. Comment on `lut._translate` |
| Per-channel loops and `cv2.LUT` float routes in `lut.py`, `_apply_float_lut` | [#302](https://github.com/ashvardanian/StringZilla/issues/302) open, no PR | Writable LUT outputs, float32 tables, interleaved per-channel lookup | First release that ships it and beats the current routes. Comment on `lut._translate` |

## PyTorch

Measured 2026-12-14 on Apple M4 Max (arm64), torch 2.15.0, one thread; Linux x86-64 and nightly not checked.

| Glue | Upstream | Remove when |
| --- | --- | --- |
| `tensor_bridge._MIN_SPLIT_PIXELS` family, `cv2.split` routes | [pytorch/pytorch#209550](https://github.com/pytorch/pytorch/issues/209550) open: `permute(2,0,1).contiguous()` is 4-9x slower than `cv2.split` for uint8 and 2-3.5x for float16/float32 at C=2..4 | First release that closes the gap, then re-measure the `_MIN_*_SPLIT_PIXELS` thresholds |
| `geometric.flip_volume`, `rot90_volume`, `ops_misc.hflip` (float16 through int16 views) | [pytorch/pytorch#209551](https://github.com/pytorch/pytorch/issues/209551) open: float16/bfloat16 `flip` along the last dim is ~4x slower than int16 (`rot90` follows) | First release where native float16 `flip` ties int16 |
| `geometric._can_resize3d_numpy_torch` (`antialias` excluded) | [pytorch/pytorch#191896](https://github.com/pytorch/pytorch/issues/191896) open: no `antialias` for 5D trilinear | First release that accepts `antialias=True` on 5D input |
| `geometric._resize3d_torch_cpu` uint8 widening | [pytorch/pytorch#191907](https://github.com/pytorch/pytorch/issues/191907) open, [PR #193017](https://github.com/pytorch/pytorch/pull/193017) closed unmerged: CPU trilinear `interpolate` rejects uint8 | First release that accepts uint8 |

## Glue with no upstream Issue

Found during the audit; no Issue exists, so there is no removal condition yet.

- `utils.maybe_process_in_chunks` callers in `filtering.py` (box blur, erode, dilate, convolve, unsharp mask above 4 channels).
- `tensor_bridge._opencv_storage`: uint16 views for `cv2.split`, `cv2.mixChannels` and `cv2.flip` on float16; no CV_16F Issue exists for them, and #30216, #30366 and #30360 do not remove them.
- `utils._clip_float16_opencv`: float16 `clip` through `cv2.min`/`cv2.max` on bit patterns.
- `geometric._float16_nearest_integer_source`, `_warp_affine_float16`: float16 and two-byte pixels moved as integers through OpenCV.

## Checked, no glue

- OpenCV [#30783](https://github.com/opencv/opencv/issues/30783) (Python bindings narrow int64 arrays), [PR #30784](https://github.com/opencv/opencv/pull/30784) open, opt-in through `cv2.setUseExactNumpyDtypes(True)`: Albucore passes no int64 arrays to `cv2.transpose` or `cv2.rotate`, so there is nothing to delete. Albucore could use the flag if it ever does.
- OpenCV [#30813](https://github.com/opencv/opencv/issues/30813) (uint8 RGB addition with a shared float32 field), [PR #30814](https://github.com/opencv/opencv/pull/30814) closed 2026-12-09: the `arithmetic._add_field` routes are speed choices, not a workaround for a missing feature.

## Not upstream

Not tracked here because upstream is unlikely to change: platform thresholds and routing, the `out=` ownership contract, explicit `layout`, and the `torch.from_numpy` limits (negative strides, read-only storage, byte order).
