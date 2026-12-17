# ruff: noqa: INP001, T201
"""Compare ``resize3d(..., out=)`` with copying the returned view into the same array, on one CPU thread.

    uv run python benchmarks/benchmark_resize3d_out.py
"""

from __future__ import annotations

import benchmark_threads
import cv2
import numpy as np
import torch
from timing import bench_wall_ms

from albucore import resize3d

SIZES = (((16, 64, 64), (32, 128, 128)), ((32, 128, 160), (48, 192, 240)), ((32, 128, 160), (16, 64, 80)))


def main() -> None:
    print(benchmark_threads.configure_libraries(torch, cv2))
    print("| input -> output | dtype | C | resize + copy, ms | out=, ms |")
    print("|---|---|---:|---:|---:|")
    generator = np.random.default_rng(0)
    for shape, size in SIZES:
        for dtype in (np.uint8, np.float16, np.float32):
            for channels in (1, 3, 4, 5):
                volume = (generator.random((*shape, channels)) * 255).astype(dtype)
                out = np.empty((*size, channels), dtype=dtype)
                copied = bench_wall_ms(lambda v=volume, s=size, o=out: np.copyto(o, resize3d(v, s))).median
                direct = bench_wall_ms(lambda v=volume, s=size, o=out: resize3d(v, s, out=o)).median
                print(f"| {shape} -> {size} | {dtype.__name__} | {channels} | {copied:.3f} | {direct:.3f} |")


if __name__ == "__main__":
    main()
