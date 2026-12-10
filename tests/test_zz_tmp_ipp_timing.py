import time
import warnings

import cv2
import numpy as np

from albucore import warp_affine, warp_perspective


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


def test_tmp_timing() -> None:
    cv2.setNumThreads(0)
    affine = np.float32([[0.96, -0.28, 20], [0.28, 0.96, -30]])
    perspective = np.float32([[0.96, -0.28, 20], [0.28, 0.96, -30], [1e-4, 5e-5, 1]])
    lines = ["TIMING before(cv2) after(albucore)"]
    for name, before, after, matrix in (
        ("affine", cv2.warpAffine, warp_affine, affine),
        ("perspective", cv2.warpPerspective, warp_perspective, perspective),
    ):
        for dtype in (np.uint8, np.float32):
            for channels in (1, 2, 3, 5, 9, 128):
                cells = []
                for size in (256, 512, 1024):
                    image = np.random.default_rng(0).integers(0, 256, (size, size, channels)).astype(dtype)
                    old = _ms(lambda: before(image, matrix, (size, size), flags=cv2.INTER_NEAREST))
                    new = _ms(lambda: after(image, matrix, (size, size), cv2.INTER_NEAREST))
                    cells.append(f"{old:.3f}/{new:.3f}({new / old:.2f}x)")
                lines.append(f"{name} {dtype.__name__} c{channels} " + " ".join(cells))
    warnings.warn("\n" + "\n".join(lines), stacklevel=1)
