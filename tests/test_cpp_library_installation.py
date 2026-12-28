"""Test that C++ sessions install libraries through apt."""

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from llm_sandbox.const import SupportedLanguage
from llm_sandbox.core.config import SessionConfig
from llm_sandbox.data import ConsoleOutput
from llm_sandbox.exceptions import CommandFailedError

from .test_session_base import MockBaseSession


@pytest.mark.skipif(sys.platform == "win32", reason="Sandbox containers use a POSIX shell")
class TestCppLibraryInstallation:
    """C++ libraries install in images that carry no apt package lists."""

    @staticmethod
    def _install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *calls: list[str], online: bool = True) -> list:
        """Install libraries with a stub apt-get that behaves like the real one, and return its calls."""
        lists, workdir, log = tmp_path / "lists", tmp_path / "work", tmp_path / "log"
        lists.mkdir(exist_ok=True)
        workdir.mkdir()
        stub = tmp_path / "bin" / "apt-get"
        stub.parent.mkdir()
        stub.write_text(f"""#!/bin/sh
echo "$@" >> {log}
if [ "$1" = update ]; then
    [ {online} = True ] || {{ echo "W: Failed to fetch, no network" >&2; exit 0; }}
    touch {lists}/deb.debian.org_dists_main_Packages.lz4
    exit 0
fi
ls {lists}/*_Packages* > /dev/null 2>&1 || {{ echo "E: Unable to locate package" >&2; exit 100; }}
[ -d {workdir}/apt-cache/archives/partial ] || {{ echo "E: Archives directory is missing" >&2; exit 100; }}
case " $* " in *" -y "*) ;; *) echo "Abort." >&2; exit 1 ;; esac
""")
        stub.chmod(0o755)
        monkeypatch.setattr("llm_sandbox.core.session_base.APT_LISTS_DIR", str(lists), raising=False)
        monkeypatch.setenv("PATH", f"{stub.parent}{os.pathsep}{os.environ['PATH']}")
        session = MockBaseSession(SessionConfig(lang=SupportedLanguage.CPP, workdir=str(workdir)))

        def execute(command: str, workdir: str | None = None, **_: Any) -> ConsoleOutput:
            result = subprocess.run(  # noqa: S603
                shlex.split(command), cwd=workdir, capture_output=True, text=True, check=False
            )
            return ConsoleOutput(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

        with patch.object(session, "execute_command", side_effect=execute):
            for libraries in calls:
                session.install(libraries)
        return [line.split()[0] for line in log.read_text().splitlines()]

    def test_package_lists_are_fetched_once(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Several libraries and several calls share a single apt-get update."""
        calls = self._install(tmp_path, monkeypatch, ["libboost-dev", "libeigen3-dev"], ["libfmt-dev"])

        assert calls == ["update", "install", "install", "install"]

    def test_existing_package_lists_are_kept(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """An image that has package lists does not run apt-get update."""
        (tmp_path / "lists").mkdir()
        (tmp_path / "lists" / "mirror_dists_main_Packages").touch()

        assert self._install(tmp_path, monkeypatch, ["libboost-dev"]) == ["install"]

    def test_failed_update_is_reported(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The update error is raised instead of a misleading missing-package error."""
        with pytest.raises(CommandFailedError, match="no network"):
            self._install(tmp_path, monkeypatch, ["libboost-dev"], online=False)
