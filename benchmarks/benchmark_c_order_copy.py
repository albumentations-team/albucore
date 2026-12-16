"""Time block-kernel C-order copies of mirrored and transposed views against NumPy.

`copy` rows compare `np.ascontiguousarray` (before) with `c_order_copy` (after). `bridge` rows compare copying to
channel-last first (before) with passing the view to `numpy_to_tensor_layout` (after). With `--bridge-baseline`, the
`bridge` rows take `numpy_to_tensor_layout` of that `tensor_bridge.py`, for example one from `git show`, as before.
Times are the median of five alternating runs, in microseconds per call, on one CPU thread.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import platform
import sys
from functools import partial
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import median
from timeit import Timer

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import cv2
import numkong as nk
import numpy as np
import torch

import albucore
from albucore import c_order_copy
from albucore.tensor_bridge import numpy_to_tensor_layout

VIEWS = {
    "identity": lambda x: x,
    "vflip": lambda x: x[::-1],
    "hflip": lambda x: x[:, ::-1],
    "rot180": lambda x: x[::-1, ::-1],
    "transpose": lambda x: x.swapaxes(0, 1),
    "rot90": lambda x: np.rot90(x),
    "crop": lambda x: x[1:-1, 1:-1],
    "crop_hflip": lambda x: x[1:-1, -2:0:-1],
    "crop_rot180": lambda x: x[-2:0:-1, -2:0:-1],
    "crop_transpose": lambda x: x[1:-1, 1:-1].swapaxes(0, 1),
}


def _time(before, after, minimum_seconds: float) -> tuple[float, float]:
    timers = (Timer(before), Timer(after))
    count = max(5, min(20_000, round(minimum_seconds / max(timer.timeit(3) / 3 for timer in timers))))
    times: list[list[float]] = [[], []]
    for repeat in range(5):
        for index in (repeat % 2, 1 - repeat % 2):
            times[index].append(timers[index].timeit(count) * 1e6 / count)
    return median(times[0]), median(times[1])


def _copy_then_bridge(view: np.ndarray) -> torch.Tensor:
    return numpy_to_tensor_layout(c_order_copy(view), "CHW", contiguous=True)


def _baseline_bridge(path: Path):
    spec = importlib.util.spec_from_file_location("baseline_tensor_bridge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return partial(module.numpy_to_tensor_layout, layout="CHW", contiguous=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 96, 128, 224, 512, 1024])
    parser.add_argument("--channels", type=int, nargs="+", default=[1, 3, 4, 5, 9])
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    parser.add_argument("--minimum-seconds", type=float, default=0.01)
    parser.add_argument("--bridge-baseline", type=Path)
    args = parser.parse_args()
    baseline = _baseline_bridge(args.bridge_baseline) if args.bridge_baseline else _copy_then_bridge

    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    profile = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "albucore": albucore.__file__,
        "versions": {name: version(name) for name in ("numpy", "torch", "numkong")} | {"opencv": cv2.__version__},
        "numkong": sorted(name for name, enabled in nk.get_capabilities().items() if enabled),
    }
    print(json.dumps(profile), file=sys.stderr)

    writer = csv.writer(sys.stdout)
    writer.writerow(("route", "view", "dtype", "size", "channels", "before_us", "after_us", "speedup"))
    rng = np.random.default_rng(137)
    for name, dtype, size, channels in product(
        args.views, (np.uint8, np.float16, np.float32), args.sizes, args.channels
    ):
        source = rng.integers(0, 100, (size + 2, size + 2, channels)).astype(dtype)
        view = VIEWS[name](source if name.startswith("crop") else source[1:-1, 1:-1].copy())
        routes = {
            "copy": (partial(np.ascontiguousarray, view), partial(c_order_copy, view)),
            "bridge": (
                partial(baseline, view),
                partial(numpy_to_tensor_layout, view, "CHW", contiguous=True),
            ),
        }
        for route, (before, after) in routes.items():
            if not np.array_equal(np.asarray(before()), np.asarray(after())):
                raise AssertionError((route, name, dtype, size, channels))
            old, new = _time(before, after, args.minimum_seconds)
            writer.writerow(
                (route, name, dtype.__name__, size, channels, f"{old:.2f}", f"{new:.2f}", f"{old / new:.2f}")
            )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
