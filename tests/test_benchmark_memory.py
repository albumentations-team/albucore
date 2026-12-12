"""Linux memory accounting for benchmark workers."""

from pathlib import Path
from unittest.mock import patch

import pytest

from benchmarks.benchmark_memory import read_rss_kib


def test_rss_counters_are_distinct() -> None:
    with patch.object(Path, "read_text", return_value="VmHWM: 250 kB\nVmRSS: 123 kB\n"):
        assert read_rss_kib("VmRSS") == 123
        assert read_rss_kib("VmHWM") == 250


def test_missing_peak_is_not_zero() -> None:
    with patch.object(Path, "read_text", return_value="VmRSS: 123 kB\n"), pytest.raises(RuntimeError, match="VmHWM"):
        read_rss_kib("VmHWM")
