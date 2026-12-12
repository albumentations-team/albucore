"""Linux resident memory counters for isolated benchmark workers."""

from pathlib import Path
from typing import Literal


def read_rss_kib(counter: Literal["VmRSS", "VmHWM"]) -> int:
    """Read current or peak RSS from the worker's procfs status."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(f"{counter}:"):
            return int(line.split()[1])
    msg = f"Missing {counter} in /proc/self/status"
    raise RuntimeError(msg)


def reset_peak_rss_kib() -> int:
    """Reset the Linux high-water mark and return the baseline RSS."""
    Path("/proc/self/clear_refs").write_text("5")
    return read_rss_kib("VmRSS")
