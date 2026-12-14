from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numkong as nk
import pytest


def test_router_benchmark_refuses_restricted_neon_by_default() -> None:
    if sys.platform != "darwin" or platform.machine().lower() not in {"arm64", "aarch64"}:
        pytest.skip("The NumKong sysctl restriction applies to macOS ARM64.")

    if nk.get_capabilities().get("neon", False):
        pytest.skip("Native NumKong NEON detection succeeds in this process.")

    repo_root = Path(__file__).parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / "benchmarks" / "benchmark_router_synthetic.py"),
            "--quick",
            "--threads",
            "1",
            "--repeats",
            "1",
            "--warmup",
            "0",
        ],
        capture_output=True,
        text=True,
        cwd=repo_root,
        timeout=30,
    )

    if result.returncode != 2 or "sysctl" not in result.stderr:
        pytest.fail(f"Expected restricted-NEON preflight to refuse timing; got {result.returncode}: {result.stderr}")


def test_operand_workloads_use_their_public_router(tmp_path: Path) -> None:
    repo_root = Path(__file__).parents[1]
    output = tmp_path / "router.json"
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(repo_root),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "NO_ALBUMENTATIONS_UPDATE": "1",
        },
    )

    subprocess.run(
        [
            sys.executable,
            str(repo_root / "benchmarks" / "benchmark_router_synthetic.py"),
            "--quick",
            "--threads",
            "1",
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--allow-restricted-isa",
            "--output-json",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=repo_root,
        env=env,
        timeout=60,
    )

    result = json.loads(output.read_text(encoding="utf-8"))
    metadata = result["meta"]
    rows = result["rows"]
    assert metadata["allow_restricted_isa"] is True
    if sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        expected_isa_mode = "native" if nk.get_capabilities().get("neon", False) else "restricted-diagnostic"
    else:
        expected_isa_mode = "not-apple-arm64"
    assert metadata["numkong_isa_mode"] == expected_isa_mode
    expected = {"add_channel", "add_field", "multiply_channel", "multiply_field"}
    failures = [
        (row["op"], row["layout"], row["shape"], row["dtype"], row["detail"])
        for row in rows
        if row["op"] in expected and row["status"] != "ok"
    ]
    observed = {row["op"] for row in rows if row["op"] in expected and row["status"] == "ok"}

    assert observed == expected, f"Missing operand workloads: {expected - observed}; failures: {failures}"


def test_source_provenance_distinguishes_checkout_archive_and_installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.metadata
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
    import benchmark_router_synthetic as bench

    class _FakeDist:
        def __init__(self, version: str, init_path: Path) -> None:
            self.version = version
            self._init_path = init_path

        def locate_file(self, rel: str) -> Path:
            assert rel == "albucore/__init__.py"
            return self._init_path

    # 1. Clean git checkout matching installed editable distribution
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    (checkout / "albucore").mkdir()
    checkout_init = checkout / "albucore" / "__init__.py"
    checkout_init.write_text("")
    (checkout / "pyproject.toml").write_text('[project]\nname = "albucore"\nversion = "0.3.15"\n')
    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: _FakeDist("0.3.15", checkout_init),
    )
    monkeypatch.setattr(bench, "_git_head_short", lambda root: "abc1234")
    prov_checkout = bench._source_provenance(SimpleNamespace(__file__=str(checkout_init), __version__="0.3.15"), None)  # noqa: SLF001
    assert prov_checkout["imported_source_kind"] == "git_checkout"
    assert prov_checkout["albucore_version"] == "0.3.15"
    assert prov_checkout["distribution_version"] == "0.3.15"
    assert prov_checkout["source_revision"] == "abc1234"
    assert prov_checkout["imported_matches_distribution"] is True
    assert prov_checkout["metadata_mismatch"] is False
    assert str(tmp_path) not in json.dumps(prov_checkout)

    # 2. Source archive with older editable distribution installed
    archive = tmp_path / "archive"
    (archive / "albucore").mkdir(parents=True)
    archive_init = archive / "albucore" / "__init__.py"
    archive_init.write_text("")
    (archive / "pyproject.toml").write_text('[project]\nname = "albucore"\nversion = "0.3.15"\n')
    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: _FakeDist("0.3.11", checkout_init),
    )
    prov_archive = bench._source_provenance(
        SimpleNamespace(__file__=str(archive_init), __version__="0.3.11"),
        "db734b2",
    )  # noqa: SLF001
    assert prov_archive["imported_source_kind"] == "source_archive"
    assert prov_archive["albucore_version"] == "0.3.15"
    assert prov_archive["distribution_version"] == "0.3.11"
    assert prov_archive["source_version"] == "0.3.15"
    assert prov_archive["source_revision"] == "db734b2"
    assert prov_archive["imported_matches_distribution"] is False
    assert prov_archive["metadata_mismatch"] is True
    assert "does not match installed distribution metadata" in capsys.readouterr().err
    assert str(tmp_path) not in json.dumps(prov_archive)

    # 3. Installed PyPI wheel in site-packages
    site = tmp_path / "site-packages"
    (site / "albucore").mkdir(parents=True)
    site_init = site / "albucore" / "__init__.py"
    site_init.write_text("")
    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: _FakeDist("0.3.14", site_init),
    )
    prov_pkg = bench._source_provenance(SimpleNamespace(__file__=str(site_init), __version__="0.3.14"), "pypi-0.3.14")  # noqa: SLF001
    assert prov_pkg["imported_source_kind"] == "installed_package"
    assert prov_pkg["albucore_version"] == "0.3.14"
    assert prov_pkg["source_version"] is None
    assert prov_pkg["source_revision"] == "pypi-0.3.14"
    assert prov_pkg["imported_matches_distribution"] is True
    assert prov_pkg["metadata_mismatch"] is False
    assert str(tmp_path) not in json.dumps(prov_pkg)
