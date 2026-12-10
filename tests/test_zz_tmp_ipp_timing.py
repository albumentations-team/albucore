import time
import warnings

import cv2
import numpy as np


def test_tmp_ipp_timing() -> None:
    cv2.setNumThreads(0)
    matrix = np.float32([[0.96, -0.28, 20], [0.28, 0.96, -30]])
    lines = [f"ipp={cv2.ipp.useIPP()} {cv2.__version__}"]
    for size in (256, 512, 1024):
        for dtype, channels in ((np.uint8, 1), (np.uint8, 3), (np.uint8, 4), (np.uint16, 1), (np.float32, 1), (np.float32, 3)):
            image = np.random.default_rng(0).integers(0, 256, (size, size, channels)).astype(dtype)
            best = {True: 1e9, False: 1e9}
            for _ in range(7):
                for flag in best:
                    cv2.ipp.setUseIPP(flag)
                    start = time.perf_counter()
                    for _ in range(10):
                        cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_NEAREST)
                    best[flag] = min(best[flag], (time.perf_counter() - start) * 100)
            cv2.ipp.setUseIPP(True)
            lines.append(f"{size} {dtype.__name__} c{channels} ipp {best[True]:.3f} off {best[False]:.3f}")
    warnings.warn("\n" + "\n".join(lines), stacklevel=1)
