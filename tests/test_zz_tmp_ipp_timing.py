import time
import warnings

import cv2
import numpy as np

import albucore.geometric as geometric


def _ms(function: object) -> float:
    start = time.perf_counter()
    function()
    number = max(1, int(0.01 / (time.perf_counter() - start)))
    best = 1e9
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(number):
            function()
        best = min(best, (time.perf_counter() - start) / number)
    return best * 1000


def test_tmp_timing(monkeypatch: object) -> None:
    cv2.setNumThreads(0)
    affine = np.float32([[0.96, -0.28, 20], [0.28, 0.96, -30]])
    perspective = np.float32([[0.96, -0.28, 20], [0.28, 0.96, -30], [1e-4, 5e-5, 1]])
    lines = ["TIMING split / map"]
    for name, warp, matrix in (("affine", geometric.warp_affine, affine), ("perspective", geometric.warp_perspective, perspective)):
        for dtype in (np.uint8, np.float16, np.float32):
            for channels in (5, 6, 7, 8):
                cells = []
                for size in (256, 512, 1024):
                    image = np.random.default_rng(0).integers(0, 256, (size, size, channels)).astype(dtype)
                    values = []
                    for limit in (8, 4):
                        monkeypatch.setattr(geometric, "_WARP_NEAREST_MAX_SPLIT_CHANNELS", limit)
                        values.append(_ms(lambda: warp(image, matrix, (size, size), cv2.INTER_NEAREST)))
                    cells.append(f"{values[0]:.3f}/{values[1]:.3f}")
                lines.append(f"{name} {dtype.__name__} c{channels} " + " ".join(cells))
    warnings.warn("\n" + "\n".join(lines), stacklevel=1)
