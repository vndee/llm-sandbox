"""Regression tests for shell quoting of library specifiers in install commands."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from llm_sandbox.const import SupportedLanguage
from llm_sandbox.core.config import SessionConfig
from llm_sandbox.data import ConsoleOutput
from llm_sandbox.language_handlers.cpp_handler import CppHandler
from llm_sandbox.language_handlers.go_handler import GoHandler
from llm_sandbox.language_handlers.java_handler import JavaHandler
from llm_sandbox.language_handlers.javascript_handler import JavaScriptHandler
from llm_sandbox.language_handlers.python_handler import PythonHandler
from llm_sandbox.language_handlers.ruby_handler import RubyHandler
from llm_sandbox.language_handlers.runtime_context import RuntimeContext

from .test_session_base import MockBaseSession

if TYPE_CHECKING:
    from pathlib import Path

PYTHON_SHELL_SENSITIVE_SPECS = [
    "Django>=4.2",
    "requests>=2.0,<3.0",
    "numpy<2.0",
    "scipy<=1.14",
    "requests>2.0",
    "package[extra1,extra2]",
    "requests==2.*",
    "scipy~=1.11",
    "wheel!=0.40.0",
    "pkg==1!2.0.post1+local",
]

# Files planted in workdir to catch unquoted glob expansion of [extra1,extra2] and 2.*.
DECOY_FILES = ("packagee", "requests==2.txt")


def _write_pip_stub(stub_path: Path, capture_file: Path) -> None:
    """Create an executable stub that records the exact argv passed to pip."""
    stub_path.parent.mkdir(parents=True, exist_ok=True)
    stub_path.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"capture = pathlib.Path({str(capture_file)!r})\n"
        "existing = json.loads(capture.read_text()) if capture.exists() else []\n"
        "existing.append(sys.argv[1:])\n"
        "capture.write_text(json.dumps(existing))\n",
        encoding="utf-8",
    )
    stub_path.chmod(0o755)


def _setup_workdir(tmp_path: Path) -> Path:
    workdir = tmp_path / "sandbox"
    workdir.mkdir()
    for name in DECOY_FILES:
        (workdir / name).touch()
    return workdir


@pytest.mark.skipif(sys.platform == "win32", reason="Sandbox containers use a POSIX shell")
class TestPosixShellInstallQuoting:
    """Verify shell-backed runtimes (Kubernetes, Bubblewrap, NsJail) pass specs verbatim."""

    @pytest.mark.parametrize("spec", PYTHON_SHELL_SENSITIVE_SPECS)
    def test_python_handler_with_runtime_context_preserves_spec_under_sh(self, tmp_path: Path, spec: str) -> None:
        """Version bounds and extras are not treated as shell redirections or globs."""
        workdir = _setup_workdir(tmp_path)
        cache_dir = workdir / ".sandbox-pip-cache"
        capture = tmp_path / "argv.json"
        pip_stub = tmp_path / "bin" / "pip"
        _write_pip_stub(pip_stub, capture)

        context = RuntimeContext(
            workdir=str(workdir),
            pip_executable_path=str(pip_stub),
            pip_cache_dir=str(cache_dir),
        )
        command = PythonHandler().get_library_installation_command(spec, runtime_context=context)

        result = subprocess.run(  # noqa: S603
            ["/bin/sh", "-c", f"cd {shlex.quote(str(workdir))} && {command}"],
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0, f"stderr={result.stderr!r} cmd={command!r}"
        assert json.loads(capture.read_text(encoding="utf-8")) == [
            ["install", spec, "--cache-dir", str(cache_dir)],
        ]
        assert sorted(p.name for p in workdir.iterdir()) == sorted(DECOY_FILES)

    @pytest.mark.parametrize("spec", PYTHON_SHELL_SENSITIVE_SPECS)
    def test_python_handler_fallback_preserves_spec_under_sh(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec: str
    ) -> None:
        """The AbstractLanguageHandler fallback also quotes shell metacharacters."""
        workdir = _setup_workdir(tmp_path)
        capture = tmp_path / "argv.json"
        pip_stub = tmp_path / "bin" / "pip"
        _write_pip_stub(pip_stub, capture)
        monkeypatch.setenv("PATH", f"{pip_stub.parent}{os.pathsep}{os.environ['PATH']}")

        command = PythonHandler().get_library_installation_command(spec)

        result = subprocess.run(  # noqa: S603
            ["/bin/sh", "-c", command],
            cwd=workdir,
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0, f"stderr={result.stderr!r} cmd={command!r}"
        assert json.loads(capture.read_text(encoding="utf-8")) == [["install", spec]]
        assert sorted(p.name for p in workdir.iterdir()) == sorted(DECOY_FILES)

    def test_base_session_install_under_posix_shell(self, tmp_path: Path) -> None:
        """BaseSession.install passes versioned specs intact when commands run via /bin/sh -c."""
        workdir = _setup_workdir(tmp_path)
        capture = tmp_path / "argv.json"
        pip_stub = workdir / ".sandbox-venv" / "bin" / "pip"
        _write_pip_stub(pip_stub, capture)

        session = MockBaseSession(SessionConfig(lang=SupportedLanguage.PYTHON, workdir=str(workdir)))
        specs = ["requests>=2.0,<3.0", "Django>=4.2", "package[extra1,extra2]", "requests==2.*"]

        def execute(command: str, workdir: str | None = None, **_: Any) -> ConsoleOutput:
            shell_cmd = f"cd {shlex.quote(workdir)} && {command}" if workdir else command
            proc = subprocess.run(  # noqa: S603
                ["/bin/sh", "-c", shell_cmd],
                capture_output=True,
                text=True,
                check=False,
            )
            return ConsoleOutput(exit_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        with patch.object(session, "execute_command", side_effect=execute):
            session.install(specs)

        expected = [["install", spec, "--cache-dir", session.pip_cache_dir_path] for spec in specs]
        assert json.loads(capture.read_text(encoding="utf-8")) == expected
        assert sorted(p.name for p in workdir.iterdir() if not p.name.startswith(".")) == sorted(DECOY_FILES)


class TestContainerSplitCompatibility:
    """Verify shlex.split (used by Docker, Podman, Micromamba) recovers exact specs."""

    _CONTEXT = RuntimeContext(
        workdir="/sandbox",
        pip_executable_path="/sandbox/.sandbox-venv/bin/pip",
        pip_cache_dir="/sandbox/.sandbox-pip-cache",
    )

    @pytest.mark.parametrize("spec", [*PYTHON_SHELL_SENSITIVE_SPECS, "requests", "numpy==1.26.0"])
    def test_shlex_split_roundtrip(self, spec: str) -> None:
        """Docker/Podman shlex.split and Micromamba wrapping recover the exact specifier."""
        handler = PythonHandler()
        command = handler.get_library_installation_command(spec, runtime_context=self._CONTEXT)
        expected = ["/sandbox/.sandbox-venv/bin/pip", "install", spec, "--cache-dir", "/sandbox/.sandbox-pip-cache"]

        assert shlex.split(command) == expected
        assert shlex.split(f"micromamba run -n base {command}") == ["micromamba", "run", "-n", "base", *expected]
        assert shlex.split(handler.get_library_installation_command(spec)) == ["pip", "install", spec]

    @pytest.mark.parametrize("spec", PYTHON_SHELL_SENSITIVE_SPECS)
    def test_shell_sensitive_specs_are_single_quoted(self, spec: str) -> None:
        """Specs containing POSIX shell metacharacters are single-quoted in the command."""
        handler = PythonHandler()
        assert f"'{spec}'" in handler.get_library_installation_command(spec, runtime_context=self._CONTEXT)
        assert handler.get_library_installation_command(spec) == f"pip install '{spec}'"

    def test_plain_identifiers_remain_unquoted(self) -> None:
        """Existing command format stays unchanged for plain package names."""
        assert PythonHandler().get_library_installation_command("requests") == "pip install requests"
        assert PythonHandler().get_library_installation_command("numpy==1.26.0") == "pip install numpy==1.26.0"
        assert JavaScriptHandler().get_library_installation_command("@scope/pkg@1.0.0") == (
            "npm install @scope/pkg@1.0.0"
        )
        assert GoHandler().get_library_installation_command("example.com/mod@v1.2.3") == (
            "go get example.com/mod@v1.2.3"
        )
        assert RubyHandler().get_library_installation_command("nokogiri:1.15.0") == "gem install nokogiri:1.15.0"
        assert CppHandler().get_library_installation_command("libssl-dev") == "apt-get install -y libssl-dev"
        assert CppHandler().get_library_installation_command("g++") == "apt-get install -y g++"
        assert JavaHandler().get_library_installation_command("org.apache.commons:commons-lang3") == (
            "mvn org.apache.commons:commons-lang3"
        )
