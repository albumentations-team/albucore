# Albucore micro-benchmarks

Scripts here time **NumKong vs OpenCV / NumPy / LUT** and compare **`albucore.stats`** to plain NumPy. They are **not** shipped with the wheel; run from a **git checkout** (or any tree where `albucore` is importable, e.g. editable install).

## Setup

```bash
uv sync --extra headless --extra torch
```

`uv sync` installs the versions in `uv.lock` and is suitable for repeatable local iteration. Final correctness,
performance, and memory acceptance uses the latest Python 3.11-compatible dependency profile in
[`docs/performance-optimization.md`](../docs/performance-optimization.md). Verify installed versions and imported
source paths before recording results; a test run from a stale lock or virtual environment does not satisfy that gate.

On macOS ARM64, run NumKong benchmarks outside the agent sandbox (Codex: request escalated permissions; Claude Code: disable the sandbox for that command) so `sysctl` feature detection succeeds. The router
benchmark refuses to time by default when NumKong reports `neon=false`; `--allow-restricted-isa` produces diagnostic-only
results whose JSON metadata records the restricted mode. Do not use capability overrides to make those results look native.

Run each script from the **repository root** so imports resolve:

```bash
uv run python benchmarks/<script>.py
```

Shared helper: [`timing.py`](timing.py) — **`bench_wall_ms`** (median, mean, sample **std**, **MAD**, `n`) and **`median_ms`** (median only, backward compatible). Router JSON stores **`ms_median ± ms_std`**-style fields for error bars.

### Copies in timed loops (intentional)

Many microbenchmarks use **`img.copy()`** / **`np.ascontiguousarray(base.copy())`** so each iteration starts from an untouched buffer and matches APIs that expect contiguous inputs. That adds allocator traffic versus a single in-place buffer, but keeps comparisons fair and avoids cross-iteration mutation. The **router** harness times public functions the same way typical callers see them (often a fresh output array).

NumKong exposes **`out=`** on some APIs, but **`nk.zeros` + `out=`** can cost an extra full buffer zero-fill vs using the library’s returned `Tensor` + **`np.frombuffer`**; benchmark before switching production paths.

## Scripts

| Script | Purpose |
|--------|---------|
| [`benchmark_lut_allocation.py`](benchmark_lut_allocation.py) | Paired public uint8 LUT timings against a saved `lut.py`, including tiny/HWC/batch/volume inputs, strides, explicit outputs, traced allocations and fresh-process RSS. |
| [`benchmark_add_weighted.py`](benchmark_add_weighted.py) | Public `add_weighted` and NumPy/OpenCV/NumKong float32 backends on the issue #130 `[0, 255]` matrix. |
| [`benchmark_numkong_vs_albucore_backends.py`](benchmark_numkong_vs_albucore_backends.py) | Large Markdown tables: `add_weighted`, global mean/std, per-channel stats — matches methodology in [`docs/numkong-performance.md`](../docs/numkong-performance.md). |
| [`benchmark_mean_std_global.py`](benchmark_mean_std_global.py) | Paired NumPy/OpenCV global float32 `std` and `mean_std` timings across tiny, HWC, and batched inputs, with high-offset, near-constant, constant, and subnormal accuracy checks. |
| [`benchmark_normalize_per_image_global.py`](benchmark_normalize_per_image_global.py) | Paired public NumPy float32 global-image normalization against OpenCV-backed mean/std, including allocation, `out`, and numerical fallback cases. |
| [`benchmark_normalize_per_image_tensor_batch.py`](benchmark_normalize_per_image_tensor_batch.py) | Paired float32 NCHW/NCDHW Tensor batch normalization against vectorized per-batch NumPy statistics, with allocating and supplied-output paths. |
| [`benchmark_remap3d_batch_preallocation.py`](benchmark_remap3d_batch_preallocation.py) | List-plus-stack reference and per-volume `grid_sampler_3d.out` writes, checking public parity, paired latency, and repeated fresh-process peak RSS. |
| [`benchmark_numkong_arithmetic.py`](benchmark_numkong_arithmetic.py) | Scalar/array multiply & add: production APIs vs `nk.scale` / `blend` / `fma`. |
| [`benchmark_numkong.py`](benchmark_numkong.py) | Smaller sweeps: `cdist`, blend, 1D `scale`/`fma`, misc. |
| [`benchmark_pairwise_distances.py`](benchmark_pairwise_distances.py) | Public pairwise distances versus the norm/dot baseline before #197; routing boundaries, dimensions, dtypes, strides, and NumPy/Tensor containers. |
| [`benchmark_numkong_astype.py`](benchmark_numkong_astype.py) | NumKong 7.8 buffer-first cast: previous NumPy `rint`+clip and isolated cast paths across HWC/XHWC contiguous and strided inputs. |
| [`benchmark_float_cast.py`](benchmark_float_cast.py) | Exact FP16↔FP32 public NumPy/Tensor casts, CPU/layout/size boundaries, owned-output NumKong and Torch candidates. `--with-routers` includes complete float32 working bridges; `--routers-only` runs those bridges alone. |
| [`benchmark_float_cast_guard.py`](benchmark_float_cast_guard.py) | Paired FP16→FP32 cast: the unguarded image/mask/volume route (`vector_field=False`) against the `remap` vector-field route with its finiteness scan, allocating and with `out`. |
| [`benchmark_tensor_shared_lut.py`](benchmark_tensor_shared_lut.py) | Paired public shared uint8 LUT timings on contiguous CPU Tensors versus the prior copy-then-translate path, with allocating/`out` modes across CHW/NCHW/CDHW sizes. `--numpy-candidate` adds byte-indexed NumPy. |
| [`benchmark_float16_to_uint8.py`](benchmark_float16_to_uint8.py) | Public FP16→uint8 conversion versus the pre-LUT Torch/NumKong path, including the macOS 12,288- and Linux 8,192-element route boundaries, allocating and output modes, read-only inputs, and every binary16 encoding. |
| [`benchmark_box_blur.py`](benchmark_box_blur.py) | Public FP32 `box_blur` against OpenCV's source-copy plus in-place route over HWC C=1/3/9. |
| [`benchmark_uint8_field_multiply_box_blur.py`](benchmark_uint8_field_multiply_box_blur.py) | Paired previous and candidate routes for uint8 field `multiply` (uint8 and float32 fields) and uint8 `box_blur`, timed directly so platforms without the public route can be compared; asserts bitwise equality. |
| [`benchmark_uint8_public_routes.py`](benchmark_uint8_public_routes.py) | Public uint8 NumPy and Tensor calls changed by the 2026-11 uint8 audit; records medians and output hashes so two source trees can be compared with `--compare`. |
| [`benchmark_convolve_separable.py`](benchmark_convolve_separable.py) | Public float32 `convolve` against the previous direct `filter2D` route for Gaussian rank-1 kernels; checks numerical parity and includes route-detection cost. |
| [`benchmark_morphology_identity.py`](benchmark_morphology_identity.py) | Paired public `erode`/`dilate` calls against the prior OpenCV route for 1×1 and center-only kernels; records the copy-route boundary across uint8/float16/float32 and HWC C=1/3/9. |
| [`benchmark_masked_equalize.py`](benchmark_masked_equalize.py) | Public masked RGB equalization against the previous per-channel histogram and LUT loop for shared, per-channel, and row-crop masks. |
| [`benchmark_elementwise.py`](benchmark_elementwise.py) | Public `exp`/`sqrt` vs NumPy/OpenCV: canonical non-square HWC C=1/3/9 and DHWC, tiny Python `math`, strided inputs, and explicit output reuse. |
| [`benchmark_torch_cpu.py`](benchmark_torch_cpu.py) | Complete CPU NumPy→Torch→NumPy candidates for uint8/float16/float32, including zero-copy wrappers, public Albucore routers, Torch/OpenCV thread counts, semantic checks, HWC, and an optional DHWC matrix. It measures the configured production router by default; `--disable-public-torch-route` measures the prior backend baseline. |
| [`benchmark_torch_uint8_lut.py`](benchmark_torch_uint8_lut.py) | Shared and per-channel uint8 LUTs: Albucore and NumPy byte indexing versus Torch eager’s int32/int64 index casts and separately warmed `torch.compile`. |
| [`benchmark_resize3d.py`](benchmark_resize3d.py) | Full CPU `resize3d` paths for NumPy `DHWC`: pure NumPy, OpenCV packing, native 3D Torch, and batched 2D Torch for unchanged depth. Use `--scenario xy_down` or `--scenario xy_half`; repeat `--shape D,H,W,C` to vary depth at fixed H/W and channels. |
| [`benchmark_resize3d_nearest.py`](benchmark_resize3d_nearest.py) | Exact public nearest downscale comparison against the previous OpenCV H/W plus depth packing route for C3 volumes and all supported image dtypes. |
| [`benchmark_resize3d_tensor.py`](benchmark_resize3d_tensor.py) | CPU Tensor→Tensor `resize3d`: native Torch, zero-copy Tensor→NumPy→Tensor bridge, and the public router across contiguous and channel-last-strided `CDHW` inputs. |
| [`benchmark_warp_affine3d.py`](benchmark_warp_affine3d.py) | Full CPU `warp_affine3d` NumPy `DHWC` route: control-data normalization, native 3D baseline, sampling, uint8 repair, and public dispatch. Use `--scenario xy` for the shared-plane route. |
| [`benchmark_warp_affine3d_xy_nearest.py`](benchmark_warp_affine3d_xy_nearest.py) | Exact baseline/public comparison for XY nearest masks and volume/mask pairs. Writes CSV timing summaries and JSON metadata; `--rss` measures fresh-process memory. |
| [`benchmark_warp_affine3d_tensor.py`](benchmark_warp_affine3d_tensor.py) | CPU Tensor→Tensor `warp_affine3d`: native `affine_grid`, manual-grid and coverage-fill diagnostic candidates, and public routing across contiguous and channel-last-strided `CDHW` inputs. |
| [`benchmark_remap3d.py`](benchmark_remap3d.py) | Complete CPU `remap3d` matrix: public NumPy `DHWC`, public direct Tensor `CDHW`, and a Tensor-to-NumPy-to-Tensor bridge baseline across sizes, dtypes, grids, strides, borders, raw timings, and RSS. |
| [`benchmark_warp_affine3d_batch.py`](benchmark_warp_affine3d_batch.py) | Full-path comparison for rank-5 `warp_affine3d`: single-volume loop, `N × C` folding, direct native-N sampling, public batch dispatch, and the Tensor→NumPy→Tensor bridge. Use `--xy-only` to preserve depth and compare the shared-plane route. |
| [`benchmark_remap3d_batch.py`](benchmark_remap3d_batch.py) | Full-path comparison for rank-5 `remap3d`: single-volume loop, `N × C` folding, direct native-N sampling, public batch dispatch, and the Tensor→NumPy→Tensor bridge. |
| [`benchmark_sampling3d_batch_memory.py`](benchmark_sampling3d_batch_memory.py) | Isolated-process peak RSS for loop, folded, direct native-N, public dispatch, and Tensor→NumPy→Tensor batch routes. |
| [`benchmark_pad3d.py`](benchmark_pad3d.py) | Paired one-thread constant padding: `np.pad`, allocation/fill/copy, border-only writes, complete NumPy/Torch bridges, native Torch layouts, and public `pad3d`. Covers volumes, int16 masks, tuple fills, strides, and identity. |
| [`benchmark_gaussian_blur3d.py`](benchmark_gaussian_blur3d.py) | Paired full-path Torch versus packed OpenCV XY + Torch-depth `gaussian_blur3d` on NumPy `DHWC` and Tensor `CDHW`; `--tensor-contiguous` checks contiguous Tensor inputs and `--rss` measures fresh-process peak memory. |
| [`benchmark_stats.py`](benchmark_stats.py) | Quick smoke: `albucore.stats.mean_std` vs NumPy reference on a few shapes. |
| [`benchmark_reduce_sum.py`](benchmark_reduce_sum.py) | `albucore.stats.reduce_sum` (NumKong uint8 routing) vs `numpy.sum` global / per-channel. |
| [`benchmark_router_synthetic.py`](benchmark_router_synthetic.py) | Public numerical operations from **`albucore.__all__`** (excluding types, metadata, and helpers) on NumPy inputs, with HWC images and HWC/NHWC statistics. Add **`--with-geometric`** for 2D/3D geometric and volume-batch routers. Defaults **`--repeats 21`**, **`--warmup 5`**, and **`--threads 1`**; JSON records library versions, NumKong CPU capabilities, effective thread settings, and spread (`ms_std`, `ms_mad`). Use **`--interleave-float16`** for paired float16/float32 timings on the same half-quantized values, with call order alternated per sample. **`--skip-ops`** omits routers (no rows), and **`--benchmark-label`** is stored in JSON metadata. |
| [`benchmark_tensor_router_paired.py`](benchmark_tensor_router_paired.py) | Public eager CPU Tensor routes for the function routers and, with **`--with-geometric`**, all geometric exports and volume batches. Run with `uv run --extra torch python benchmarks/benchmark_tensor_router_paired.py --with-geometric`. Pairs float16/float32 calls on identical half-quantized values across CHW/NCHW/CDHW/NCDHW; batch-capable image operations also use N=4 NCHW cases. Tensor and control preparation are excluded; bridge, dispatch, kernel, and output are timed. Exactly half-representable full-array controls use matching input dtypes. HWC uses the canonical router grid, NCHW uses its batch grid, and 3D uses the DHWC volume grid. Defaults to 21 image samples and 7 volume samples per dtype pair. |
| [`compare_router_json.py`](compare_router_json.py) | Markdown report: ratios from medians; full table shows **median ± σ** and MAD columns when present. Sections for **new-only** / **baseline-only** `ok` cells. |
| [`benchmark_minmax_ravel.py`](benchmark_minmax_ravel.py) | Prints Markdown tables: `Tensor.minmax()` vs NumPy min+max on raveled `(H,W,C)`. |
| [`benchmark_normalize_numkong_patterns.py`](benchmark_normalize_numkong_patterns.py) | NumKong “how to normalize” patterns: per-channel `nk.scale` (ImageNet α/β), `minmax`+`scale`, vs OpenCV/NumPy; 2D `sum`/`norm` per-channel stats vs `cv2.meanStdDev` / NumPy. |
| [`benchmark_sum_mean_std_ravel.py`](benchmark_sum_mean_std_ravel.py) | Prints Markdown tables: NumPy vs NumKong sum/mean/std on `(H,W,C)`. |
| [`benchmark_add_uint8_channels.py`](benchmark_add_uint8_channels.py) | uint8 scalar add: OpenCV vs LUT vs NumKong vs NumPy vs `add(..., scalar)` wrapper (C=5..9, several spatial sizes). |
| [`benchmark_grayscale_paths.py`](benchmark_grayscale_paths.py) | Grayscale / routing sanity: uint8 per-channel multiply LUT vs OpenCV; float→uint8 NumPy vs cv2 (and cv2 (H,W,1) quirk). |
| [`benchmark_scale_vs_lut.py`](benchmark_scale_vs_lut.py) | **`nk.scale` vs StringZilla translate (full-buffer) vs `cv2.LUT`** on uint8 — affine multiply-by-constant across the canonical HWC / DHWC shape grid; `median ± MAD` columns. |
| [`benchmark_median_blur.py`](benchmark_median_blur.py) | Public `median_blur` router across canonical non-square HWC sizes, 1/3/9 channels, uint8/float16/float32, and kernels 3/5/7. Defaults to one thread. Float32 inputs are widened from the matching half values; float16/float32 calls are paired and interleaved. `--with-tensor` adds public CHW and NCHW C=1 float16/float32 `ksize=5` pairs, including bridge and output restoration. `--with-data-patterns` adds C=1 `ksize=5` measurements for signed zeros, mixed signs, and sparse zero values. |
| [`benchmark_lut_backends.py`](benchmark_lut_backends.py) | StringZilla `translate` vs `cv2.LUT` on uint8: shared `(256,)` and per-channel `(256,1,C)` LUTs, allocation and supplied-output paths; HWC and DHWC shapes. LUTs are **non-trivial** (fixed-seed `permutation(256)`). |
| [`benchmark_lut_stringzilla_out.py`](benchmark_lut_stringzilla_out.py) | Previous copy-then-inplace StringZilla route vs public `apply_uint8_lut(..., out=...)` using `translate(out=...)`; separate contiguous outputs across the canonical HWC grid. |
| [`benchmark_cv2_lut_vs_sz_lut_minimal.py`](benchmark_cv2_lut_vs_sz_lut_minimal.py) | Tiny standalone repro (no `albucore`): shared **permutation** LUT, markdown table — for upstream issues. |
| [`probes/opencv_behavior_probe.py`](probes/opencv_behavior_probe.py) | Raw OpenCV behavior probe for version upgrades: shape preservation, high-channel flip, geometry, resize, border, and median blur support. |

## Router regression guard

Use the router benchmark to compare the current tree against a released baseline. The HWC grid uses
non-square sizes so height-width swaps are visible.

```bash
uv run python benchmarks/benchmark_router_synthetic.py \
  --threads 1 \
  --output-json benchmarks/results/router-current.json

uv run --no-project --with albucore==<previous-version> \
  --with opencv-python-headless --with numkong --with stringzilla --with numpy \
  python benchmarks/benchmark_router_synthetic.py \
  --output-json benchmarks/results/router-previous.json

uv run python benchmarks/compare_router_json.py \
  benchmarks/results/router-current.json \
  benchmarks/results/router-previous.json \
  benchmarks/results/REPORT_router_current_vs_previous.md
```

For a fast advisory run, add `--quick --repeats 7 --warmup 2`. See
[`docs/maintaining/performance-policy.md`](../docs/maintaining/performance-policy.md) for threshold
policy.

### What compares what (sanity / routing)

| Script | Public operation API | NumKong | OpenCV | LUT | NumPy |
|--------|---------------------------|---------|--------|-----|-------|
| [`benchmark_add_weighted.py`](benchmark_add_weighted.py) | **`add_weighted`** | **Yes** | **Yes** | — | **Yes** |
| [`benchmark_router_synthetic.py`](benchmark_router_synthetic.py) | **Yes** — times whatever each export routes to | No (unless the export calls NK internally) | No (unless routed) | No (unless routed) | No (unless routed) |
| [`benchmark_numkong_vs_albucore_backends.py`](benchmark_numkong_vs_albucore_backends.py) | No | **Yes** | **Yes** | **Yes** (uint8 where applicable) | **Yes** |
| [`benchmark_numkong_arithmetic.py`](benchmark_numkong_arithmetic.py) | Partial (`multiply` / `add(..., field)` paths) | **Yes** | **Yes** | **Yes** (uint8) | Via prod APIs |
| [`benchmark_add_uint8_channels.py`](benchmark_add_uint8_channels.py) | **`add(..., scalar)`** | **`_scale_numkong`** | OpenCV with saturation | LUT | Saturated int16 reference |
| [`benchmark_scale_vs_lut.py`](benchmark_scale_vs_lut.py) | No | **`nk.scale`** | **`cv2.LUT`** | **StringZilla translate full-buffer** | — |
| [`benchmark_numkong.py`](benchmark_numkong.py) | No | **Yes** | If installed | — | **Yes** |
| [`benchmark_elementwise.py`](benchmark_elementwise.py) | **Yes** | `minmax` guard candidate | **Yes** | — | **Yes** |

The **router** JSON is the regression guard vs an older wheel; it does **not** sweep alternate backends for the same op. Use the **multi-backend** scripts when checking “are we missing a faster library path?”.

## LUT allocation

Shared uint8 LUT allocation writes directly into a NumPy-owned buffer through StringZilla `translate(out=...)`.
To compare the public router with the read-only allocation path from [#219](https://github.com/albumentations-team/albucore/issues/219):

```bash
git show 4d798c76385f964b7688ce2ec1bf5f75f2bb72a3:albucore/lut.py > /tmp/lut-before.py
python benchmarks/benchmark_lut_allocation.py --baseline-source /tmp/lut-before.py \
  --output benchmarks/results/lut-allocation.json
```

The report records paired timings, source hashes, dependency versions, imported paths, thread settings,
and three fresh-process memory samples per variant for contiguous and strided inputs. Completed timing cells resume
only when the recorded environment and sources match. Run macOS ARM64 measurements outside the sandbox as described above.

## 3D benchmark entry points

The single-volume scripts check the rank-4 path. The batch scripts time the rank-5 path with one shared matrix or grid, including layout conversion and output restoration. Start with:

```bash
uv run python benchmarks/benchmark_warp_affine3d.py --quick --threads 1
uv run python benchmarks/benchmark_warp_affine3d_tensor.py --quick --threads 1
uv run python benchmarks/benchmark_warp_affine3d_batch.py --quick --threads 1
uv run python benchmarks/benchmark_warp_affine3d_batch.py --full --threads 1 \
  --output benchmarks/results/benchmark_warp_affine3d_batch.md
uv run python benchmarks/benchmark_sampling3d_batch_memory.py \
  --output benchmarks/results/benchmark_sampling3d_batch_memory.md
```

For `remap3d`, run the rank-4 and rank-5 matrices. The batch benchmark also varies NumPy/Tensor grid containers:

```bash
uv run python benchmarks/benchmark_remap3d.py --quick --threads 1
uv run python benchmarks/benchmark_remap3d.py --full --threads 1 --output benchmarks/results/benchmark_remap3d.md
uv run python benchmarks/benchmark_remap3d_batch.py --quick --threads 1
uv run python benchmarks/benchmark_remap3d_batch.py --full --threads 1 \
  --output benchmarks/results/benchmark_remap3d_batch.md
```

## Dataset-driven benchmarks

End-to-end throughput over real image folders (not in `benchmarks/`):

```bash
./benchmark.sh <data_dir> [options]
```

See [`benchmark.sh`](../benchmark.sh) for flags.

Dtype conversion workloads use `convert_dtype_float16`, `convert_dtype_float32`, and
`convert_dtype_uint8`, each with an explicit target dtype. Historical result artifacts
retain the API names recorded when they were measured: `to_float` normalized uint8
to float32, and `from_float` converted floating inputs to an explicit target dtype.

Fixed floating targets are measured independently in the NumPy router harness. The
interleaved float16/float32 and Tensor paired harnesses mark these targets as skipped:
one source dtype would return by identity while the other allocates a cast. The uint8
target still compares quantization work for both floating source dtypes.

## External measurements

Generated results are local output and must not be committed or force-added. Preserve raw runs as external
artifacts. Keep only current routing decisions in the existing docs, with the source revision and a link to evidence.

The router, XY-nearest and filtering cleanup runners accept output paths outside the checkout
or under ignored `benchmarks/results/`. Other paths inside the checkout are rejected before measurement.

[Archived benchmark measurements](https://github.com/albumentations-team/albucore/releases/download/0.3.4/albucore-benchmark-data-20261104.zip) contain the removed historical reports and data. The archive manifest
maps original paths to all preserved content versions. Scripts may still write to ignored `benchmarks/results/`.
