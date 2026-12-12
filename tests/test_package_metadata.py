"""Package metadata failures during import."""

from importlib.metadata import PackageNotFoundError
from runpy import run_module
from unittest.mock import patch

import pytest


def test_missing_distribution_allows_source_import() -> None:
    with patch("importlib.metadata.metadata", side_effect=PackageNotFoundError("albucore")):
        package = run_module("albucore.__init__")
    assert package["__version__"] == "unknown"


def test_unexpected_metadata_failure_propagates() -> None:
    with (
        patch("importlib.metadata.metadata", side_effect=RuntimeError("broken metadata")),
        pytest.raises(RuntimeError, match="broken metadata"),
    ):
        run_module("albucore.__init__")
