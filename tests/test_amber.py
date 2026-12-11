"""Tests for the Amber backend with a mocked Amber SDK client."""

import contextlib
import io
import logging
import tarfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from amber_sdk import AmberNotFoundError, ExecResult

from llm_sandbox import SandboxBackend, SandboxSession, get_backend
from llm_sandbox.amber import (
    _PREPARE_SCRIPT,
    AMBER_BIN_DIR_NAME,
    DEFAULT_AMBER_WORKDIR,
    AmberContainerAPI,
    SandboxAmberSession,
)
from llm_sandbox.exceptions import (
    CommandEmptyError,
    ContainerError,
    MissingDependencyError,
    NotOpenSessionError,
    SandboxTimeoutError,
    SecurityError,
)

BIN_DIR = f"{DEFAULT_AMBER_WORKDIR}/{AMBER_BIN_DIR_NAME}"
SANDBOX_PATH = "/usr/local/bin:/usr/bin:/bin"

ExecHandler = Callable[..., ExecResult | None]


def _tar(members: dict[str, bytes]) -> bytes:
    """Build a tar archive whose members hold the given bytes."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _make_sandbox(handler: ExecHandler | None = None) -> MagicMock:
    """Return a fake sandbox that answers the workdir step and then defers to ``handler``."""
    sandbox = MagicMock()
    sandbox.id = "box_test1234"

    def fake_exec(cmd: Any, **kwargs: Any) -> ExecResult:
        if isinstance(cmd, list) and cmd[:3] == ["sh", "-c", _PREPARE_SCRIPT]:
            return ExecResult(exit_code=0, stdout=SANDBOX_PATH.encode())
        if handler is not None and (result := handler(cmd, **kwargs)) is not None:
            return result
        return ExecResult(exit_code=0)

    sandbox.exec.side_effect = fake_exec
    return sandbox


def _make_client(sandbox: MagicMock) -> MagicMock:
    client = MagicMock()
    client.create.return_value = sandbox
    client.get.return_value = sandbox
    return client


def _open_session(handler: ExecHandler | None = None, **kwargs: Any) -> tuple[SandboxAmberSession, MagicMock]:
    sandbox = _make_sandbox(handler)
    sandbox.info.network = kwargs.get("network", "trusted")
    kwargs.setdefault("skip_environment_setup", True)
    session = SandboxAmberSession(client=_make_client(sandbox), **kwargs)
    session.open()
    return session, sandbox


class TestInit:
    """Construction validates options and does not reach the network."""

    @patch("llm_sandbox.amber.AmberClient")
    def test_defaults(self, client_class: MagicMock) -> None:
        """A new session uses a writable workdir and creates no client until open."""
        session = SandboxAmberSession()
        client_class.assert_not_called()
        assert session.config.workdir == DEFAULT_AMBER_WORKDIR
        assert session.config.lang == "python"
        assert session.sandbox_id is None
        assert not session.is_open

    def test_none_workdir_uses_default(self) -> None:
        """The artifact wrapper can pass workdir=None."""
        assert SandboxAmberSession(workdir=None).config.workdir == DEFAULT_AMBER_WORKDIR

    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("image", "python:3.12"),
            ("dockerfile", "Dockerfile"),
            ("keep_template", True),
            ("commit_container", True),
            ("runtime_configs", {"mem_limit": "1g"}),
        ],
    )
    def test_rejects_container_options(self, option: str, value: object) -> None:
        """Amber has no images, so container options fail instead of being ignored."""
        with pytest.raises(ValueError, match=f"does not support: {option}"):
            SandboxAmberSession(**{option: value})

    def test_rejects_client_and_api_key(self) -> None:
        """Only one credential source is accepted."""
        with pytest.raises(ValueError, match="either client or api_key"):
            SandboxAmberSession(client=MagicMock(), api_key="key")

    @pytest.mark.parametrize("workdir", ["relative", "/a/../b", "/a b", "/a;rm -rf ~", "/$(id)", "/", "//", "/."])
    def test_rejects_unsafe_workdir(self, workdir: str) -> None:
        """The base session puts workdir into shell commands, so unsafe paths are refused."""
        with pytest.raises(ValueError, match="workdir"):
            SandboxAmberSession(workdir=workdir)

    @pytest.mark.parametrize("container_id", ["", "   "])
    def test_rejects_empty_container_id(self, container_id: str) -> None:
        """An empty ID would count as attached yet create a sandbox that close() never deletes."""
        with pytest.raises(ValueError, match="container_id must be a non-empty string"):
            SandboxAmberSession(container_id=container_id)

    def test_rejects_unknown_option(self) -> None:
        """A misspelled option is an error, not a silent default."""
        with pytest.raises(TypeError):
            SandboxAmberSession(netwrok="none")  # type: ignore[call-arg]


class TestLifecycle:
    """Open creates and prepares a sandbox; close always removes what the session created."""

    def test_open_creates_sandbox_and_prepares_workdir(self) -> None:
        """Create options pass through, and the workdir step uses an argument vector."""
        session, sandbox = _open_session(size="s", network="none", labels={"run": "t"}, ttl_seconds=600)
        client = session.client
        assert client is not None
        client.create.assert_called_once_with(
            size="s", network="none", allow_hosts=None, labels={"run": "t"}, ttl_seconds=600
        )
        sandbox.exec.assert_called_once()
        assert sandbox.exec.call_args.args[0] == ["sh", "-c", _PREPARE_SCRIPT, "sh", BIN_DIR]
        assert session._env == {"PATH": f"{BIN_DIR}:{SANDBOX_PATH}", "PYTHONUNBUFFERED": "1"}
        assert session.sandbox_id == "box_test1234"
        assert session.is_open

    def test_default_create_options(self) -> None:
        """Without options the sandbox gets the trusted network and a one-hour lease."""
        session, _ = _open_session()
        assert session.client is not None
        session.client.create.assert_called_once_with(
            size="mu", network="trusted", allow_hosts=None, labels=None, ttl_seconds=3600
        )

    def test_second_open_keeps_the_first_sandbox(self) -> None:
        """Opening an open session creates no second sandbox and keeps the first one."""
        session, sandbox = _open_session()
        client = session.client
        assert client is not None
        session.open()
        client.create.assert_called_once()
        assert session.container is sandbox
        session.close()
        sandbox.delete.assert_called_once_with()

    def test_close_deletes_once_and_keeps_supplied_client(self) -> None:
        """A second close is harmless, and a caller's client stays open."""
        session, sandbox = _open_session()
        client = session.client
        assert client is not None
        session.close()
        session.close()
        sandbox.delete.assert_called_once_with()
        client.close.assert_not_called()
        assert session.sandbox_id is None
        assert not session.is_open

    @patch("llm_sandbox.amber.AmberClient")
    def test_owned_client_is_created_on_open_and_closed_on_close(self, client_class: MagicMock) -> None:
        """The session owns a client made from api_key."""
        sandbox = _make_sandbox()
        client_class.return_value = owned = _make_client(sandbox)
        session = SandboxAmberSession(api_key="test-key", skip_environment_setup=True)
        session.open()
        session.close()
        client_class.assert_called_once_with(api_key="test-key")
        owned.close.assert_called_once_with()
        sandbox.delete.assert_called_once_with()
        assert session.client is None

    def test_context_manager_deletes_on_error(self) -> None:
        """An error inside the with block still deletes the sandbox."""
        sandbox = _make_sandbox()
        session = SandboxAmberSession(client=_make_client(sandbox), skip_environment_setup=True)
        with pytest.raises(RuntimeError), session:
            raise RuntimeError
        sandbox.delete.assert_called_once_with()

    @patch("llm_sandbox.amber.AmberClient")
    def test_failed_workdir_deletes_sandbox(self, client_class: MagicMock) -> None:
        """A workdir the sandbox user cannot create fails fast and leaves nothing running."""
        sandbox = MagicMock()
        sandbox.id = "box_test1234"
        sandbox.exec.return_value = ExecResult(
            exit_code=1, stderr=b"mkdir: cannot create directory '/sandbox': Permission denied"
        )
        client_class.return_value = _make_client(sandbox)
        session = SandboxAmberSession(workdir="/sandbox")
        with pytest.raises(ContainerError, match="Permission denied.*writable workdir"):
            session.open()
        sandbox.delete.assert_called_once_with()
        client_class.return_value.close.assert_called_once_with()
        assert not session.is_open

    def test_failed_environment_setup_deletes_sandbox(self) -> None:
        """An SDK error during setup propagates after cleanup."""
        error = AmberNotFoundError(status=404, code="not_found", message="gone")

        def fail(_cmd: Any, **_kwargs: Any) -> ExecResult:
            raise error

        sandbox = _make_sandbox(fail)
        session = SandboxAmberSession(client=_make_client(sandbox))
        with pytest.raises(AmberNotFoundError):
            session.open()
        sandbox.delete.assert_called_once_with()

    def test_failed_delete_is_logged_not_raised(self, caplog: pytest.LogCaptureFixture) -> None:
        """Cleanup errors do not hide the caller's own exception."""
        session, sandbox = _open_session()
        sandbox.delete.side_effect = RuntimeError("network down")
        with caplog.at_level(logging.WARNING):
            session.close()
        assert [record.levelno for record in caplog.records] == [logging.WARNING]
        assert "box_test1234" in caplog.text
        assert "network down" in caplog.text

    @patch("llm_sandbox.amber.AmberClient")
    def test_failed_delete_is_retried_by_the_next_close(self, client_class: MagicMock) -> None:
        """A sandbox that could not be deleted stays queued, and the owned client stays open for the retry."""
        sandbox = _make_sandbox()
        client_class.return_value = owned = _make_client(sandbox)
        session = SandboxAmberSession(api_key="test-key", skip_environment_setup=True)
        session.open()
        sandbox.delete.side_effect = [RuntimeError("network down"), None]
        session.close()
        assert not session.is_open
        owned.close.assert_not_called()
        session.close()
        assert sandbox.delete.call_count == 2
        owned.close.assert_called_once_with()
        session.close()
        assert sandbox.delete.call_count == 2

    def test_already_deleted_sandbox_is_not_retried(self) -> None:
        """A sandbox that is already gone counts as deleted."""
        session, sandbox = _open_session()
        sandbox.delete.side_effect = AmberNotFoundError(status=404, code="not_found", message="gone")
        session.close()
        session.close()
        sandbox.delete.assert_called_once_with()

    @patch.object(SandboxAmberSession, "_start_session_timer", autospec=True)
    def test_session_timer_starts_after_the_sandbox_exists(self, start_timer: MagicMock) -> None:
        """The session timer cannot fire while the sandbox is created, so it always has a sandbox to delete."""
        handles: list[object] = []
        start_timer.side_effect = lambda session: handles.append(session.container)
        session, sandbox = _open_session()
        assert handles == [sandbox]
        session.close()

    @patch.object(SandboxAmberSession, "_start_session_timer", autospec=True)
    def test_session_timeout_during_open_is_not_an_attribute_error(self, start_timer: MagicMock) -> None:
        """A session timer that closes the session during open() makes open() fail cleanly."""
        start_timer.side_effect = lambda session: session.close()
        sandbox = _make_sandbox()
        session = SandboxAmberSession(client=_make_client(sandbox), skip_environment_setup=True)
        with pytest.raises(NotOpenSessionError):
            session.open()
        sandbox.delete.assert_called_once_with()
        assert not session.is_open

    @patch("llm_sandbox.amber.AmberClient")
    def test_deletion_during_open_keeps_the_new_client(self, client_class: MagicMock) -> None:
        """A deletion that runs while open() creates the sandbox does not close the client that open() uses."""
        sandbox = _make_sandbox()
        client_class.return_value = client = _make_client(sandbox)
        session = SandboxAmberSession(api_key="test-key", skip_environment_setup=True)

        def create(**_kwargs: Any) -> MagicMock:
            cleanup = threading.Thread(target=session._delete_pending)
            cleanup.start()
            cleanup.join(5)
            return sandbox

        client.create.side_effect = create
        session.open()
        client.close.assert_not_called()
        assert session.client is client
        session.close()
        client.close.assert_called_once_with()

    @pytest.mark.parametrize("container_id", [None, "box_existing1"])
    def test_close_during_create_or_attach_leaves_the_session_closed(self, container_id: str | None) -> None:
        """A close() that runs while open() waits for the SDK wins: the late sandbox is deleted or detached."""
        sandbox = _make_sandbox()
        client = _make_client(sandbox)
        session = SandboxAmberSession(client=client, container_id=container_id, skip_environment_setup=True)

        def close_meanwhile(*_args: Any, **_kwargs: Any) -> MagicMock:
            closer = threading.Thread(target=session.close)
            closer.start()
            closer.join(5)
            return sandbox

        client.create.side_effect = close_meanwhile
        client.get.side_effect = close_meanwhile
        with pytest.raises(NotOpenSessionError):
            session.open()
        assert not session.is_open
        assert session.container is None
        if container_id is None:
            sandbox.delete.assert_called_once_with()
        else:
            sandbox.delete.assert_not_called()
            sandbox.close.assert_called_once_with()

    def test_session_timer_closes_its_own_sandbox(self) -> None:
        """When the session timer fires, the session closes and its sandbox is deleted."""
        session, sandbox = _open_session(session_timeout=60)
        timer = session._session_timer
        assert timer is not None
        timer.cancel()
        timer.function()
        assert not session.is_open
        sandbox.delete.assert_called_once_with()

    def test_old_session_timer_does_not_close_a_reopened_session(self) -> None:
        """A timer callback that runs late belongs to the sandbox it started with, not to a later one."""
        old, new = _make_sandbox(), _make_sandbox()
        client = MagicMock()
        client.create.side_effect = [old, new]
        session = SandboxAmberSession(client=client, skip_environment_setup=True, session_timeout=60)
        session.open()
        timer = session._session_timer
        assert timer is not None
        session.close()
        session.open()
        timer.function()
        assert session.is_open
        assert session.container is new
        new.delete.assert_not_called()
        session.close()

    def test_timer_during_the_last_setup_command_fails_open(self) -> None:
        """A session timeout during the last setup command makes open() fail, not return a closed session."""

        def handler(cmd: Any, **_kwargs: Any) -> ExecResult | None:
            if isinstance(cmd, str) and cmd.startswith("mkdir -p") and cmd.endswith(".sandbox-pip-cache"):
                timer = session._session_timer
                assert timer is not None
                fire = threading.Thread(target=timer.function)
                fire.start()
                fire.join(5)
            return None

        sandbox = _make_sandbox(handler)
        sandbox.info.network = "none"
        session = SandboxAmberSession(client=_make_client(sandbox), network="none", session_timeout=60)
        with pytest.raises(NotOpenSessionError):
            session.open()
        sandbox.delete.assert_called_once_with()
        assert not session.is_open

    @patch("llm_sandbox.amber.AmberClient")
    def test_reopen_waits_for_the_timeout_deletion(self, client_class: MagicMock) -> None:
        """open() after a timeout lets the old deletion finish first, so it cannot close the client in use."""
        release = threading.Event()

        def handler(cmd: Any, **_kwargs: Any) -> ExecResult | None:
            if isinstance(cmd, str) and cmd.startswith("python "):
                release.wait(5)
            return None

        old, new = _make_sandbox(handler), _make_sandbox()
        old.delete.side_effect = lambda: release.wait(5)
        first, second = _make_client(old), _make_client(new)
        client_class.side_effect = [first, second]
        session = SandboxAmberSession(api_key="test-key", skip_environment_setup=True, execution_timeout=0.2)
        session.open()
        with pytest.raises(SandboxTimeoutError):
            session.run("while True: pass")
        threading.Timer(0.2, release.set).start()
        session.open()
        old.delete.assert_called_once_with()
        first.close.assert_called_once_with()
        first.create.assert_called_once()
        second.create.assert_called_once()
        assert session.container is new
        second.close.assert_not_called()
        session.close()

    def test_existing_sandbox_is_attached_and_not_deleted(self) -> None:
        """A sandbox passed by ID belongs to the caller."""
        session, sandbox = _open_session(container_id="box_existing1")
        assert session.client is not None
        session.client.get.assert_called_once_with("box_existing1")
        session.client.create.assert_not_called()
        session.close()
        sandbox.delete.assert_not_called()
        sandbox.close.assert_called_once_with()

    def test_missing_existing_sandbox(self) -> None:
        """An unknown sandbox ID becomes a ContainerError."""
        client = MagicMock()
        client.get.side_effect = AmberNotFoundError(status=404, code="not_found", message="no such sandbox")
        session = SandboxAmberSession(client=client, container_id="box_missing1")
        with pytest.raises(ContainerError, match="box_missing1"):
            session.open()
        client.create.assert_not_called()

    def test_environment_setup_runs_with_session_path(self) -> None:
        """Python setup runs in the sandbox with the session bin directory first on PATH."""
        session, sandbox = _open_session(skip_environment_setup=False)
        commands = [call.args[0] for call in sandbox.exec.call_args_list[1:]]
        venv = f"{DEFAULT_AMBER_WORKDIR}/.sandbox-venv"
        assert f"python -m venv --system-site-packages {venv}" in commands
        assert any(isinstance(c, str) and c.startswith(f"{venv}/bin/pip install --upgrade pip") for c in commands)
        for call in sandbox.exec.call_args_list[1:]:
            if isinstance(call.args[0], str):
                assert call.kwargs["env"]["PATH"].startswith(f"{BIN_DIR}:")
        session.close()


class TestOffline:
    """A sandbox without network skips network-only setup and refuses installs clearly."""

    def test_offline_python_setup_skips_pip_upgrade(self) -> None:
        """The venv is created, and pip is not asked to reach an index it cannot reach."""
        session, sandbox = _open_session(network="none", skip_environment_setup=False)
        commands = [call.args[0] for call in sandbox.exec.call_args_list[1:]]
        venv = f"{DEFAULT_AMBER_WORKDIR}/.sandbox-venv"
        assert commands == [
            f"python -m venv --system-site-packages {venv}",
            f"mkdir -p {DEFAULT_AMBER_WORKDIR}/.sandbox-pip-cache",
        ]
        session.close()

    def test_offline_venv_failure_fails_open(self) -> None:
        """If the venv cannot be created, open() fails with the command output and deletes the sandbox."""

        def handler(cmd: Any, **_kwargs: Any) -> ExecResult | None:
            if isinstance(cmd, str) and cmd.startswith("python -m venv"):
                return ExecResult(exit_code=1, stderr=b"ensurepip is not available")
            return None

        sandbox = _make_sandbox(handler)
        sandbox.info.network = "none"
        session = SandboxAmberSession(client=_make_client(sandbox), network="none")
        with pytest.raises(ContainerError, match="ensurepip is not available"):
            session.open()
        commands = [call.args[0] for call in sandbox.exec.call_args_list[1:]]
        assert not any("mkdir" in command for command in commands)
        sandbox.delete.assert_called_once_with()
        assert not session.is_open

    def test_offline_install_raises(self) -> None:
        """Libraries need network, so the request fails before any command runs."""
        session, sandbox = _open_session(network="none")
        calls = sandbox.exec.call_count
        with pytest.raises(ValueError, match="needs network"):
            session.run("import numpy", libraries=["numpy"])
        assert sandbox.exec.call_count == calls
        sandbox.upload_file.assert_not_called()

    def test_offline_initial_libraries_fail_open_and_clean_up(self) -> None:
        """Libraries given at construction fail during open, and the sandbox is deleted."""
        sandbox = _make_sandbox()
        sandbox.info.network = "none"
        session = SandboxAmberSession(client=_make_client(sandbox), network="none", libraries=["numpy"])
        with pytest.raises(ValueError, match="needs network"):
            session.open()
        sandbox.delete.assert_called_once_with()

    def test_online_install_runs_pip(self) -> None:
        """With network, install() uses the session's virtual environment."""
        session, sandbox = _open_session(skip_environment_setup=False)
        session.install(["numpy"])
        command = sandbox.exec.call_args.args[0]
        assert command.startswith(f"{DEFAULT_AMBER_WORKDIR}/.sandbox-venv/bin/pip install numpy")


class TestExecution:
    """Commands run through the SDK with the session environment."""

    def test_execute_command(self) -> None:
        """A string command keeps its workdir, and the sandbox exit code is returned."""

        def handler(_cmd: Any, **_kwargs: Any) -> ExecResult:
            return ExecResult(exit_code=3, stdout=b"out", stderr=b"err")

        session, sandbox = _open_session(handler)
        result = session.execute_command("echo hi", workdir="/home/agent")
        call = sandbox.exec.call_args
        assert call.args[0] == "echo hi"
        assert call.kwargs["cwd"] == "/home/agent"
        assert call.kwargs["env"]["PYTHONUNBUFFERED"] == "1"
        assert (result.exit_code, result.stdout, result.stderr) == (3, "out", "err")

    def test_timed_out_command_returns_124(self) -> None:
        """The sandbox's own timeout maps to the POSIX timeout code."""
        session, _ = _open_session(lambda *_a, **_k: ExecResult(exit_code=None, timed_out=True))
        assert session.execute_command("sleep 999").exit_code == 124

    def test_encoding_errors_are_honored(self) -> None:
        """Invalid UTF-8 follows the session's encoding_errors setting."""
        session, _ = _open_session(
            lambda *_a, **_k: ExecResult(exit_code=0, stdout=b"ok\xff"), encoding_errors="replace"
        )
        assert session.execute_command("printf x").stdout == "ok�"

    def test_stream_callbacks_keep_multibyte_characters_whole(self) -> None:
        """A character split across chunks reaches the callback in one piece."""

        def handler(_cmd: Any, **kwargs: Any) -> ExecResult:
            kwargs["on_stdout"](b"caf\xc3")
            kwargs["on_stdout"](b"\xa9\n")
            kwargs["on_stderr"](b"warn")
            return ExecResult(exit_code=0, stdout="café\n".encode(), stderr=b"warn")

        session, _ = _open_session(handler)
        chunks: list[str] = []
        errors: list[str] = []
        result = session.execute_command("cat", on_stdout=chunks.append, on_stderr=errors.append)
        assert chunks == ["caf", "é\n"]
        assert errors == ["warn"]
        assert result.stdout == "café\n"

    def test_failing_callback_does_not_break_the_command(self, caplog: pytest.LogCaptureFixture) -> None:
        """A callback exception is logged and the command result still returns."""

        def handler(_cmd: Any, **kwargs: Any) -> ExecResult:
            kwargs["on_stdout"](b"x")
            return ExecResult(exit_code=0, stdout=b"x")

        def broken(_text: str) -> None:
            raise RuntimeError

        session, _ = _open_session(handler)
        with caplog.at_level(logging.WARNING):
            result = session.execute_command("echo x", on_stdout=broken)
        assert result.stdout == "x"
        assert [record.levelno for record in caplog.records] == [logging.WARNING]

    def test_dropped_output_raises(self) -> None:
        """Output that the sandbox did not keep is an error, not a shorter successful result."""
        session, _ = _open_session(lambda *_a, **_k: ExecResult(exit_code=0, stdout=b"part", dropped_bytes=10))
        with pytest.raises(ContainerError, match="dropped 10 bytes"):
            session.execute_command("yes | head -c 9999999")

    def test_empty_and_closed(self) -> None:
        """Empty commands and closed sessions fail before reaching the SDK."""
        session, _ = _open_session()
        with pytest.raises(CommandEmptyError):
            session.execute_command("")
        session.close()
        with pytest.raises(NotOpenSessionError):
            session.execute_command("true")

    def test_run_uploads_code_and_executes_it(self) -> None:
        """run() copies the code file into the workdir and runs it there."""

        def handler(cmd: Any, **_kwargs: Any) -> ExecResult | None:
            return ExecResult(exit_code=0, stdout=b"42\n") if isinstance(cmd, str) else None

        session, sandbox = _open_session(handler)
        result = session.run("print(42)")
        remote = sandbox.upload_file.call_args.args[1]
        assert remote.startswith(f"{DEFAULT_AMBER_WORKDIR}/")
        assert remote.endswith(".py")
        last = sandbox.exec.call_args
        assert last.args[0] == f"python {remote}"
        assert last.kwargs["cwd"] == DEFAULT_AMBER_WORKDIR
        assert result.stdout == "42\n"

    def test_timeout_deletes_the_sandbox(self) -> None:
        """A run that outlives execution_timeout closes the session and deletes the sandbox."""
        deleted = threading.Event()

        def handler(cmd: Any, **_kwargs: Any) -> ExecResult | None:
            if isinstance(cmd, str) and cmd.startswith("python "):
                deleted.wait(5)
                return ExecResult(exit_code=None, signal=9)
            return None

        session, sandbox = _open_session(handler, execution_timeout=0.2)
        sandbox.delete.side_effect = lambda: deleted.set()
        with pytest.raises(SandboxTimeoutError):
            session.run("while True: pass")
        assert deleted.wait(5)
        sandbox.delete.assert_called_once_with()
        assert not session.is_open

    def test_timeout_returns_before_the_delete_finishes(self) -> None:
        """The caller gets the timeout at once, and close() waits for the deletion in the background."""
        release = threading.Event()
        deleting = threading.Event()

        def handler(cmd: Any, **_kwargs: Any) -> ExecResult | None:
            if isinstance(cmd, str) and cmd.startswith("python "):
                release.wait(5)
            return None

        def slow_delete() -> None:
            deleting.set()
            release.wait(5)

        session, sandbox = _open_session(handler, execution_timeout=0.2)
        sandbox.delete.side_effect = slow_delete
        started = time.monotonic()
        with pytest.raises(SandboxTimeoutError):
            session.run("while True: pass")
        assert time.monotonic() - started < 2
        assert not session.is_open
        assert deleting.wait(5)
        release.set()
        session.close()
        sandbox.delete.assert_called_once_with()
        assert session._cleanup_thread is not None
        assert not session._cleanup_thread.is_alive()

    def test_timed_out_run_cannot_use_a_reopened_session(self, tmp_path: Path) -> None:
        """Work that goes on after its timeout fails, and does not reach the sandbox of the reopened session."""
        source = tmp_path / "code.py"
        source.write_text("print('stale')")
        resume = threading.Event()
        finished = threading.Event()
        rejected: list[NotOpenSessionError] = []

        def old_handler(cmd: Any, **_kwargs: Any) -> ExecResult | None:
            if cmd[:2] == ["mkdir", "-p"]:
                resume.wait(5)
            return None

        old, new = _make_sandbox(old_handler), _make_sandbox()
        client = MagicMock()
        client.create.side_effect = [old, new]
        session = SandboxAmberSession(client=client, skip_environment_setup=True)
        session.open()

        def stale_run() -> None:
            try:
                session.copy_to_runtime(str(source), "code.py")
                session.execute_command("python code.py")
            except NotOpenSessionError as error:
                rejected.append(error)
            finally:
                finished.set()

        with pytest.raises(SandboxTimeoutError):
            session._execute_with_timeout(stale_run, timeout=0.2)
        session.open()
        resume.set()
        assert finished.wait(5)
        assert len(rejected) == 1
        old.upload_file.assert_not_called()
        new.upload_file.assert_not_called()
        assert "python code.py" not in [call.args[0] for call in new.exec.call_args_list]
        assert session.execute_command("echo new").exit_code == 0
        old.delete.assert_called_once_with()
        new.delete.assert_not_called()
        session.close()

    def test_timed_out_copy_from_runtime_keeps_its_sandbox(self, tmp_path: Path) -> None:
        """A copy that resumes after the session reopened reads only from the sandbox it started on."""
        entered = threading.Event()
        resume = threading.Event()
        old, new = _make_sandbox(), _make_sandbox()
        client = MagicMock()
        client.create.side_effect = [old, new]
        session = SandboxAmberSession(client=client, skip_environment_setup=True)
        session.open()
        resolve = session._runtime_path

        def slow_resolve(path: str) -> str:
            entered.set()
            resume.wait(5)
            return resolve(path)

        def stale_copy() -> None:
            with contextlib.suppress(FileNotFoundError):
                session.copy_from_runtime("out.txt", str(tmp_path / "out.txt"))

        session._runtime_path = slow_resolve  # type: ignore[method-assign]
        worker = threading.Thread(target=session._execute_with_timeout, args=(stale_copy,))
        worker.start()
        assert entered.wait(5)
        session._handle_timeout()
        session.open()
        resume.set()
        worker.join(5)
        assert not worker.is_alive()
        assert any(call.args[0][0] == "tar" for call in old.exec.call_args_list)
        assert all(call.args[0][0] != "tar" for call in new.exec.call_args_list)
        session.close()

    def test_second_timeout_handler_keeps_a_reopened_session(self) -> None:
        """run() calls _handle_timeout() after the timeout. It closes the timed-out sandbox, not a reopened one."""
        release = threading.Event()
        old, new = _make_sandbox(), _make_sandbox()
        client = MagicMock()
        client.create.side_effect = [old, new]
        session = SandboxAmberSession(client=client, skip_environment_setup=True)
        session.open()
        with pytest.raises(SandboxTimeoutError):
            session._execute_with_timeout(lambda: release.wait(5), timeout=0.1)
        session.open()
        session._handle_timeout()
        release.set()
        assert session.is_open
        assert session.container is new
        new.delete.assert_not_called()
        old.delete.assert_called_once_with()
        session.close()

    def test_run_from_a_timed_out_run_is_refused(self) -> None:
        """A run started from a thread of a timed-out run, such as its output callback, does not reach a new sandbox."""
        entered = threading.Event()
        resume = threading.Event()
        refused: list[NotOpenSessionError] = []
        old, new = _make_sandbox(), _make_sandbox()
        client = MagicMock()
        client.create.side_effect = [old, new]
        session = SandboxAmberSession(client=client, skip_environment_setup=True)
        session.open()

        def callback() -> None:
            entered.set()
            resume.wait(5)
            try:
                session.run("print('nested')")
            except NotOpenSessionError as error:
                refused.append(error)

        worker = threading.Thread(target=session._execute_with_timeout, args=(callback,))
        worker.start()
        assert entered.wait(5)
        session._handle_timeout()
        session.open()
        resume.set()
        worker.join(5)
        assert len(refused) == 1
        new.upload_file.assert_not_called()
        session.close()

    @patch("llm_sandbox.amber.threading.Thread")
    def test_cleanup_thread_is_published_after_it_starts(self, thread_class: MagicMock) -> None:
        """open() and close() never see a cleanup thread that has not started, which join() would refuse."""
        session, sandbox = _open_session()
        published: list[object] = []
        thread = thread_class.return_value
        thread.start.side_effect = lambda: published.append(session._cleanup_thread)
        session._handle_timeout()
        assert published == [None]
        assert session._cleanup_thread is thread
        session.close()
        thread.join.assert_called_once_with()
        sandbox.delete.assert_called_once_with()

    def test_dropped_output_is_reported_before_a_cut_character(self) -> None:
        """With strict decoding, a character cut off by dropped output does not hide the dropped-output error."""

        def handler(_cmd: Any, **kwargs: Any) -> ExecResult:
            kwargs["on_stdout"](b"caf\xc3")
            return ExecResult(exit_code=0, stdout=b"caf\xc3", dropped_bytes=5)

        session, _ = _open_session(handler, encoding_errors="strict")
        with pytest.raises(ContainerError, match="dropped 5 bytes"):
            session.execute_command("cat", on_stdout=lambda _text: None)


class TestFiles:
    """File copies use verified SDK uploads and the shared safe tar extraction."""

    def test_copy_file_to_runtime(self, tmp_path: Path) -> None:
        """A file goes through upload_file after its parent is made without a shell."""
        source = tmp_path / "data.txt"
        source.write_text("hello")
        session, sandbox = _open_session()
        session.copy_to_runtime(str(source), "/home/agent/in/data.txt")
        assert ["mkdir", "-p", "--", "/home/agent/in"] in [call.args[0] for call in sandbox.exec.call_args_list]
        sandbox.upload_file.assert_called_once_with(str(source), "/home/agent/in/data.txt")

    def test_copy_directory_to_runtime(self, tmp_path: Path) -> None:
        """A directory goes through upload_dir."""
        (tmp_path / "a.txt").write_text("a")
        session, sandbox = _open_session()
        session.copy_to_runtime(str(tmp_path), "/home/agent/dir")
        sandbox.upload_dir.assert_called_once_with(str(tmp_path), "/home/agent/dir")

    def test_copy_to_runtime_rejects_traversal(self, tmp_path: Path) -> None:
        """A destination with '..' is refused before any upload."""
        source = tmp_path / "data.txt"
        source.write_text("x")
        session, sandbox = _open_session()
        with pytest.raises(SecurityError):
            session.copy_to_runtime(str(source), "/home/agent/../root/x")
        sandbox.upload_file.assert_not_called()

    def test_relative_destination_is_taken_from_the_workdir(self, tmp_path: Path) -> None:
        """A relative destination resolves against the workdir before the parent is made."""
        source = tmp_path / "data.txt"
        source.write_text("hello")
        session, sandbox = _open_session()
        session.copy_to_runtime(str(source), "in/data.txt")
        mkdir = ["mkdir", "-p", "--", f"{DEFAULT_AMBER_WORKDIR}/in"]
        assert mkdir in [call.args[0] for call in sandbox.exec.call_args_list]
        sandbox.upload_file.assert_called_once_with(str(source), f"{DEFAULT_AMBER_WORKDIR}/in/data.txt")

    def test_relative_destination_rejects_traversal(self, tmp_path: Path) -> None:
        """A relative destination with '..' is refused before any command runs."""
        source = tmp_path / "data.txt"
        source.write_text("x")
        session, sandbox = _open_session()
        calls = sandbox.exec.call_count
        with pytest.raises(SecurityError):
            session.copy_to_runtime(str(source), "../outside.txt")
        assert sandbox.exec.call_count == calls
        sandbox.upload_file.assert_not_called()

    def test_empty_paths_are_refused(self, tmp_path: Path) -> None:
        """An empty path does not stand for the whole workdir."""
        source = tmp_path / "data.txt"
        source.write_text("x")
        session, sandbox = _open_session()
        calls = sandbox.exec.call_count
        with pytest.raises(ValueError, match="cannot be empty"):
            session.copy_to_runtime(str(source), "")
        with pytest.raises(ValueError, match="cannot be empty"):
            session.copy_from_runtime("", str(tmp_path / "out"))
        assert sandbox.exec.call_count == calls
        sandbox.upload_file.assert_not_called()

    def test_copy_from_runtime(self, tmp_path: Path) -> None:
        """The tar command runs as an argument vector, and the file is extracted locally."""
        archive = _tar({"out.txt": b"result"})
        session, sandbox = _open_session(
            lambda cmd, **_k: ExecResult(exit_code=0, stdout=archive) if cmd[0] == "tar" else None
        )
        dest = tmp_path / "copy.txt"
        session.copy_from_runtime("/home/agent/out dir/out.txt", str(dest))
        assert sandbox.exec.call_args.args[0] == ["tar", "-C", "/home/agent/out dir", "-cf", "-", "--", "out.txt"]
        assert dest.read_bytes() == b"result"

    def test_relative_source_is_taken_from_the_workdir(self, tmp_path: Path) -> None:
        """A relative source resolves against the workdir."""
        archive = _tar({"out.txt": b"result"})
        session, sandbox = _open_session(
            lambda cmd, **_k: ExecResult(exit_code=0, stdout=archive) if cmd[0] == "tar" else None
        )
        session.copy_from_runtime("out.txt", str(tmp_path / "copy.txt"))
        assert sandbox.exec.call_args.args[0] == ["tar", "-C", DEFAULT_AMBER_WORKDIR, "-cf", "-", "--", "out.txt"]

    def test_copy_from_runtime_reports_dropped_output(self, tmp_path: Path) -> None:
        """An archive that the sandbox did not keep in full is an error, not a missing file."""
        session, _ = _open_session(
            lambda cmd, **_k: ExecResult(exit_code=0, stdout=b"part", dropped_bytes=10) if cmd[0] == "tar" else None
        )
        with pytest.raises(ContainerError, match="dropped 10 bytes"):
            session.copy_from_runtime("/home/agent/big.bin", str(tmp_path / "x"))
        assert not (tmp_path / "x").exists()

    def test_copy_from_runtime_missing_file(self, tmp_path: Path) -> None:
        """A path tar cannot read is reported as missing."""
        session, _ = _open_session(
            lambda cmd, **_k: ExecResult(exit_code=2, stderr=b"No such file") if cmd[0] == "tar" else None
        )
        with pytest.raises(FileNotFoundError):
            session.copy_from_runtime("/home/agent/missing", str(tmp_path / "x"))

    def test_copy_from_runtime_skips_escaping_members(self, tmp_path: Path) -> None:
        """An archive from the sandbox cannot write outside the destination."""
        archive = _tar({"../escape.txt": b"bad", "/abs.txt": b"bad"})
        session, _ = _open_session(
            lambda cmd, **_k: ExecResult(exit_code=0, stdout=archive) if cmd[0] == "tar" else None
        )
        dest = tmp_path / "inner" / "out"
        with pytest.raises(FileNotFoundError, match="No safe content"):
            session.copy_from_runtime("/home/agent/out", str(dest))
        assert not (tmp_path / "inner" / "escape.txt").exists()
        assert not (tmp_path / "escape.txt").exists()

    def test_get_archive_for_artifacts(self) -> None:
        """The artifact handlers read plot files through get_archive."""
        archive = _tar({"plot.png": b"\x89PNG"})
        session, _ = _open_session(
            lambda cmd, **_k: ExecResult(exit_code=0, stdout=archive) if cmd[0] == "tar" else None
        )
        bits, stat = session.get_archive("/tmp/sandbox_plots/plot.png")
        assert bits == archive
        assert stat == {"size": len(archive)}

    def test_truncated_plot_is_skipped(self, caplog: pytest.LogCaptureFixture) -> None:
        """A plot archive that the sandbox did not keep in full is skipped, so the run still returns its output."""
        session, _ = _open_session(
            lambda cmd, **_k: ExecResult(exit_code=0, stdout=b"part", dropped_bytes=10) if cmd[0] == "tar" else None
        )
        path = "/tmp/sandbox_plots/plot.png"
        with caplog.at_level(logging.WARNING):
            assert session.get_archive(path) == (b"", {})
            assert session.language_handler._extract_single_plot(session, path) is None
        assert "dropped 10 bytes" in caplog.text
        assert "Error extracting" not in caplog.text

    def test_copy_to_runtime_makes_the_parent_in_its_own_sandbox(self, tmp_path: Path) -> None:
        """A copy that pauses while the session reopens creates no directory in the new sandbox and uploads nothing."""
        source = tmp_path / "data.txt"
        source.write_text("x")
        entered = threading.Event()
        resume = threading.Event()
        refused: list[NotOpenSessionError] = []
        old, new = _make_sandbox(), _make_sandbox()
        client = MagicMock()
        client.create.side_effect = [old, new]
        session = SandboxAmberSession(client=client, skip_environment_setup=True)
        session.open()
        resolve = session._runtime_path

        def slow_resolve(path: str) -> str:
            entered.set()
            resume.wait(5)
            return resolve(path)

        def copy() -> None:
            try:
                session.copy_to_runtime(str(source), "in/data.txt")
            except NotOpenSessionError as error:
                refused.append(error)

        session._runtime_path = slow_resolve  # type: ignore[method-assign]
        worker = threading.Thread(target=copy)
        worker.start()
        assert entered.wait(5)
        session.close()
        session.open()
        resume.set()
        worker.join(5)
        assert len(refused) == 1
        assert all(call.args[0][0] != "mkdir" for call in new.exec.call_args_list)
        old.upload_file.assert_not_called()
        new.upload_file.assert_not_called()
        session.close()

    def test_get_archive_requires_open_session(self) -> None:
        """get_archive fails on a closed session."""
        with pytest.raises(NotOpenSessionError):
            SandboxAmberSession().get_archive("/tmp/x")


class TestContainerAPI:
    """The ContainerAPI adapter maps directly onto SDK calls."""

    def test_create_start_stop(self) -> None:
        """Create forwards options, start does nothing, and stop deletes."""
        client = MagicMock()
        api = AmberContainerAPI(client)
        sandbox = api.create_container({"size": "mu"})
        client.create.assert_called_once_with(size="mu")
        api.start_container(sandbox)
        api.stop_container(sandbox)
        sandbox.delete.assert_called_once_with()

    def test_dropped_output_is_not_returned_as_an_archive(self) -> None:
        """Incomplete tar output raises instead of passing part of an archive on."""
        sandbox = MagicMock()
        sandbox.exec.return_value = ExecResult(exit_code=0, stdout=b"partial", dropped_bytes=10)
        with pytest.raises(ContainerError, match="Incomplete archive of /x"):
            AmberContainerAPI(MagicMock()).copy_from_container(sandbox, "/x")

    @pytest.mark.parametrize("path", ["/", "//", "/.", "."])
    def test_path_without_a_name_is_refused(self, path: str) -> None:
        """A path without a final name fails before any command, so tar never gets an empty member."""
        sandbox = MagicMock()
        with pytest.raises(ValueError, match="below the filesystem root"):
            AmberContainerAPI(MagicMock()).copy_from_container(sandbox, path)
        sandbox.exec.assert_not_called()


class TestRegistry:
    """The backend is registered and loaded only when selected."""

    def test_capabilities(self) -> None:
        """Amber is a remote VM backend without images, pooling or interactive kernels."""
        definition = get_backend("amber")
        assert definition.builtin
        capabilities = definition.capabilities
        assert capabilities.filesystem_isolation
        assert capabilities.network_isolation
        assert capabilities.daemon_required
        assert not capabilities.container_images
        assert not capabilities.pooling
        assert not capabilities.interactive
        assert not capabilities.seccomp
        assert SandboxBackend("AMBER") == SandboxBackend.AMBER

    @patch("llm_sandbox.amber.SandboxAmberSession")
    def test_factory_passes_options(self, session_class: MagicMock) -> None:
        """SandboxSession builds the Amber session with the caller's options."""
        result = SandboxSession(backend="amber", lang="python", size="s")
        session_class.assert_called_once_with(lang="python", size="s")
        assert result is session_class.return_value

    @patch("llm_sandbox.session.find_spec", return_value=None)
    def test_missing_sdk(self, _find_spec: MagicMock) -> None:
        """Without amber-sandbox installed the error names the extra to install."""
        with pytest.raises(MissingDependencyError, match=r"llm-sandbox\[amber\]"):
            SandboxSession(backend="amber")
