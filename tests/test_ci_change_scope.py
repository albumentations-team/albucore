from __future__ import annotations

import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = REPO_ROOT / "tools" / "classify_ci_changes.py"


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write_metadata(
    repo: Path,
    version: str,
    numpy_requirement: str = "numpy>=1.24.4",
    numpy_lock_version: str = "2.2.6",
) -> None:
    (repo / "pyproject.toml").write_text(
        "\n".join(
            (
                "[project]",
                'name = "albucore"',
                f'version = "{version}"',
                f'dependencies = ["{numpy_requirement}"]',
                "",
            ),
        ),
    )
    (repo / "uv.lock").write_text(
        "\n".join(
            (
                "version = 1",
                "",
                "[[package]]",
                'name = "albucore"',
                f'version = "{version}"',
                'source = { editable = "." }',
                'dependencies = [{ name = "numpy" }]',
                "",
                "[[package]]",
                'name = "numpy"',
                f'version = "{numpy_lock_version}"',
                "",
            ),
        ),
    )


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", ".")
    _git(repo, "-c", "commit.gpgsign=false", "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _version_change(repo: Path, old_version: str = "0.2.4", new_version: str = "0.2.5") -> tuple[str, str]:
    _git(repo, "init")
    _git(repo, "config", "user.email", "ci@example.invalid")
    _git(repo, "config", "user.name", "CI Test")
    _write_metadata(repo, old_version)
    base = _commit(repo, "base")
    _write_metadata(repo, new_version)
    head = _commit(repo, "bump version")
    return base, head


def _classify(repo: Path, base: str, head: str) -> dict[str, str]:
    result = subprocess.run(
        [sys.executable, str(CLASSIFIER), "--repo", str(repo), base, head],
        check=True,
        capture_output=True,
        text=True,
    )
    return dict(line.split("=", maxsplit=1) for line in result.stdout.splitlines())


def test_version_only_change_skips_tests(tmp_path: Path) -> None:
    base, head = _version_change(tmp_path)

    assert _classify(tmp_path, base, head) == {
        "run_tests": "false",
        "docs_only": "false",
        "run_package_metadata_checks": "false",
        "run_docs_contract_checks": "false",
    }


def test_readme_only_change_skips_tests(tmp_path: Path) -> None:
    base, _ = _version_change(tmp_path)
    _write_metadata(tmp_path, "0.2.4")
    (tmp_path / "README.md").write_text("# Updated documentation\n")
    head = _commit(tmp_path, "update readme")

    assert _classify(tmp_path, base, head) == {
        "run_tests": "false",
        "docs_only": "true",
        "run_package_metadata_checks": "true",
        "run_docs_contract_checks": "false",
    }


def test_non_readme_documentation_change_skips_package_metadata_checks(tmp_path: Path) -> None:
    base, _ = _version_change(tmp_path)
    _write_metadata(tmp_path, "0.2.4")
    documentation = tmp_path / "docs" / "guide.md"
    documentation.parent.mkdir()
    documentation.write_text("# Guide\n")
    head = _commit(tmp_path, "add guide")

    assert _classify(tmp_path, base, head) == {
        "run_tests": "false",
        "docs_only": "true",
        "run_package_metadata_checks": "false",
        "run_docs_contract_checks": "false",
    }


def test_contract_documentation_change_runs_only_contract_check(tmp_path: Path) -> None:
    base, _ = _version_change(tmp_path)
    _write_metadata(tmp_path, "0.2.4")
    documentation = tmp_path / "docs" / "maintaining" / "support-policy.md"
    documentation.parent.mkdir(parents=True)
    documentation.write_text("# Support policy\n")
    head = _commit(tmp_path, "update support policy")

    assert _classify(tmp_path, base, head) == {
        "run_tests": "false",
        "docs_only": "true",
        "run_package_metadata_checks": "false",
        "run_docs_contract_checks": "true",
    }


def test_dependency_constraint_change_runs_tests(tmp_path: Path) -> None:
    base, _ = _version_change(tmp_path)
    _write_metadata(tmp_path, "0.2.5", numpy_requirement="numpy>=2.0")
    head = _commit(tmp_path, "change dependency constraint")

    assert _classify(tmp_path, base, head) == {
        "run_tests": "true",
        "docs_only": "false",
        "run_package_metadata_checks": "false",
        "run_docs_contract_checks": "false",
    }


def test_locked_dependency_change_runs_tests(tmp_path: Path) -> None:
    base, _ = _version_change(tmp_path)
    _write_metadata(tmp_path, "0.2.5", numpy_lock_version="2.3.0")
    head = _commit(tmp_path, "change locked dependency")

    assert _classify(tmp_path, base, head) == {
        "run_tests": "true",
        "docs_only": "false",
        "run_package_metadata_checks": "false",
        "run_docs_contract_checks": "false",
    }


def test_code_change_runs_tests(tmp_path: Path) -> None:
    base, _ = _version_change(tmp_path)
    (tmp_path / "albucore.py").write_text("VALUE = 1\n")
    head = _commit(tmp_path, "change code")

    assert _classify(tmp_path, base, head) == {
        "run_tests": "true",
        "docs_only": "false",
        "run_package_metadata_checks": "false",
        "run_docs_contract_checks": "false",
    }


def test_code_to_documentation_rename_runs_tests(tmp_path: Path) -> None:
    _version_change(tmp_path)
    _write_metadata(tmp_path, "0.2.4")
    source = tmp_path / "module.py"
    source.write_text("VALUE = 1\n")
    base = _commit(tmp_path, "add module")
    documentation = tmp_path / "docs" / "module.md"
    documentation.parent.mkdir()
    source.rename(documentation)
    head = _commit(tmp_path, "move module to docs")

    assert _classify(tmp_path, base, head) == {
        "run_tests": "true",
        "docs_only": "false",
        "run_package_metadata_checks": "false",
        "run_docs_contract_checks": "false",
    }


def test_missing_base_calls_git_once_and_runs_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys

    import tools.classify_ci_changes as classify_ci_changes

    calls = 0

    def fail_git_output(*args: object, **kwargs: object) -> str:
        nonlocal calls
        calls += 1
        raise subprocess.CalledProcessError(128, ["git", "diff"])

    monkeypatch.setattr(classify_ci_changes, "_git_output", fail_git_output)
    monkeypatch.setattr(sys, "argv", ["classify_ci_changes.py", "missing_base", "HEAD", "--repo", str(tmp_path)])

    assert classify_ci_changes.main() == 0
    assert calls == 1
    captured = dict(line.split("=", 1) for line in capsys.readouterr().out.strip().splitlines())
    assert captured == {
        "run_tests": "true",
        "docs_only": "false",
        "run_package_metadata_checks": "false",
        "run_docs_contract_checks": "false",
    }
