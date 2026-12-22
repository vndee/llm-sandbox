"""Amber backend: run code in remote Firecracker microVM sandboxes through the ``amber-sandbox`` SDK."""

import codecs
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

from amber_sdk import DEFAULT_TTL_SECONDS, AmberClient, AmberError, AmberNotFoundError, ExecResult, Sandbox

from llm_sandbox.const import EncodingErrorsType, SupportedLanguage
from llm_sandbox.core.config import SessionConfig
from llm_sandbox.core.session_base import BaseSession
from llm_sandbox.data import ConsoleOutput, StreamCallback
from llm_sandbox.exceptions import CommandEmptyError, ContainerError, NotOpenSessionError, SandboxTimeoutError
from llm_sandbox.security import SecurityPolicy

AmberNetwork = Literal["none", "trusted", "public"]

# Commands run as the sandbox's non-root default user, which cannot create directories such as /sandbox.
DEFAULT_AMBER_WORKDIR = "/home/agent/sandbox"
AMBER_BIN_DIR_NAME = ".sandbox-bin"

# Creates the session bin directory inside the workdir, which creates the workdir too, links `python` to
# `python3` when the template has only `python3`, and prints the sandbox PATH. The path arrives as an argument,
# never as shell text.
_PREPARE_SCRIPT = (
    'mkdir -p -- "$1" || exit 1\n'
    'if ! command -v python >/dev/null 2>&1 && python3_path="$(command -v python3)"; then\n'
    '  ln -sf -- "$python3_path" "$1/python" || exit 1\n'
    "fi\n"
    'printf %s "$PATH"\n'
)


def _validate_workdir(workdir: str) -> str:
    """Accept only an absolute path that is safe in the shell commands that the base session builds."""
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", workdir) or ".." in PurePosixPath(workdir).parts:
        msg = "workdir must be an absolute path without traversal, whitespace or shell metacharacters"
        raise ValueError(msg)
    path = PurePosixPath(workdir)
    if not path.name:
        msg = "workdir cannot be the filesystem root"
        raise ValueError(msg)
    return str(path)


class _StreamDecoder:
    """Decode streamed UTF-8 chunks for a callback without splitting multibyte characters."""

    def __init__(self, callback: StreamCallback, errors: str, on_error: Callable[[str], None]) -> None:
        """Wrap a callback with an incremental decoder."""
        self._callback = callback
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors=errors)
        self._on_error = on_error

    def __call__(self, chunk: bytes) -> None:
        """Decode a chunk and pass the complete characters to the callback."""
        self._emit(self._decoder.decode(chunk))

    def flush(self) -> None:
        """Pass any bytes held back for an incomplete character to the callback."""
        self._emit(self._decoder.decode(b"", final=True))

    def _emit(self, text: str) -> None:
        if not text:
            return
        try:
            self._callback(text)
        except Exception as e:  # noqa: BLE001 - a faulty callback must not break the command stream
            self._on_error(f"Stream callback raised an exception: {e}")


class AmberContainerAPI:
    """Amber implementation of the ContainerAPI protocol."""

    def __init__(self, client: AmberClient) -> None:
        """Initialize the Amber container API."""
        self.client = client

    def create_container(self, config: Any) -> Sandbox:
        """Create an Amber sandbox and wait until it is ready."""
        return self.client.create(**config)

    def start_container(self, container: Any) -> None:
        """Do nothing: ``AmberClient.create`` returns a running sandbox."""

    def stop_container(self, container: Any) -> None:
        """Delete the Amber sandbox."""
        container.delete()

    def execute_command(self, container: Any, command: str | Sequence[str], **kwargs: Any) -> tuple[int, ExecResult]:
        """Run a command in the sandbox.

        A string runs through ``sh -c`` in the sandbox, as on the Kubernetes backend. A sequence runs as an
        argument vector without a shell.
        """
        result = container.exec(
            command,
            cwd=kwargs.get("workdir"),
            env=kwargs.get("env"),
            on_stdout=kwargs.get("on_stdout"),
            on_stderr=kwargs.get("on_stderr"),
        )
        return result.returncode, result

    def copy_to_container(self, container: Any, src: str, dest: str, **_kwargs: Any) -> None:
        """Copy a local file or directory into the sandbox. File copies are checked by size and SHA-256."""
        if Path(src).is_dir():
            container.upload_dir(src, dest)
        else:
            container.upload_file(src, dest)

    def copy_from_container(self, container: Any, src: str, **_kwargs: Any) -> tuple[bytes, dict]:
        """Return a tar archive of a sandbox path, or empty bytes when tar cannot read the path.

        Raises:
            ValueError: If the path has no final name, such as the filesystem root.
            ContainerError: If the sandbox reports that it dropped part of the archive.

        """
        path = PurePosixPath(src)
        if not path.name:
            msg = f"Cannot archive {src}: name a file or directory below the filesystem root"
            raise ValueError(msg)
        result = container.exec(["tar", "-C", str(path.parent), "-cf", "-", "--", path.name])
        if result.dropped_bytes:
            msg = f"Incomplete archive of {src}: the sandbox dropped {result.dropped_bytes} bytes"
            raise ContainerError(msg)
        if not result.ok:
            return b"", {"size": 0}
        return result.stdout, {"size": len(result.stdout)}


class SandboxAmberSession(BaseSession):
    r"""Sandbox session that runs code in a remote Amber Firecracker microVM.

    Each session creates its own sandbox and deletes it on close, unless it attached to an existing sandbox
    through ``container_id``. Commands run as the sandbox's non-root default user. Amber has no container
    images, so ``image``, ``dockerfile``, ``commit_container``, ``keep_template`` and ``runtime_configs``
    are rejected.
    """

    def __init__(
        self,
        client: AmberClient | None = None,
        *,
        api_key: str | None = None,
        size: str = "mu",
        network: AmberNetwork = "trusted",
        allow_hosts: Sequence[str] | None = None,
        labels: Mapping[str, str] | None = None,
        ttl_seconds: int | None = DEFAULT_TTL_SECONDS,
        lang: str = SupportedLanguage.PYTHON,
        verbose: bool = False,
        stream: bool = False,
        workdir: str | None = DEFAULT_AMBER_WORKDIR,
        security_policy: SecurityPolicy | None = None,
        default_timeout: float | None = None,
        execution_timeout: float | None = None,
        session_timeout: float | None = None,
        container_id: str | None = None,
        skip_environment_setup: bool = False,
        encoding_errors: EncodingErrorsType = "strict",
        libraries: list[str] | None = None,
        image: str | None = None,
        dockerfile: str | None = None,
        keep_template: bool = False,
        commit_container: bool = False,
        runtime_configs: dict | None = None,
    ) -> None:
        r"""Initialize an Amber session. No sandbox is created until ``open()``.

        Args:
            client (AmberClient | None): Client to use. The session does not close a client that it did not
                create. If None, ``open()`` creates one with ``api_key`` and closes it on ``close()``.
            api_key (str | None): Amber API key. If None, the SDK reads ``AMBER_API_KEY`` and its other
                credential sources. Cannot be combined with ``client``.
            size (str): Sandbox size: ``"mu"``, ``"s"``, ``"m"`` or ``"l"``.
            network (AmberNetwork): ``"trusted"`` (default) allows only Amber's curated hosts, which include
                the Python and Node.js package registries, so ``install()`` works. ``"none"`` blocks all
                outbound traffic. ``"public"`` allows the whole internet.
            allow_hosts (Sequence[str] | None): Extra hosts for ``network="trusted"``.
            labels (Mapping[str, str] | None): Labels on the sandbox, to find it later.
            ttl_seconds (int | None): Lease on the sandbox, so that a crashed program does not leave it
                running. None gives a sandbox that stays until it is deleted.
            lang (str): Programming language.
            verbose (bool): Enable verbose logging.
            stream (bool): Accepted for API compatibility. Output is always collected, and the ``on_stdout``
                and ``on_stderr`` callbacks receive it as it arrives.
            workdir (str | None): Working directory in the sandbox. It must be writable by the sandbox user.
            security_policy (SecurityPolicy | None): Security policy to enforce before execution.
            default_timeout (float | None): Default timeout in seconds.
            execution_timeout (float | None): Timeout in seconds for each ``run()``. A timeout closes the
                session, which deletes a sandbox that the session created.
            session_timeout (float | None): Maximum session lifetime in seconds.
            container_id (str | None): ID of an existing Amber sandbox to attach to. The session does not
                delete it, and environment setup is skipped.
            skip_environment_setup (bool): Skip language environment setup.
            encoding_errors (EncodingErrorsType): Error handling for decoding command output.
            libraries (list[str] | None): Libraries to install during environment setup.
            image (str | None): Not supported.
            dockerfile (str | None): Not supported.
            keep_template (bool): Not supported.
            commit_container (bool): Not supported.
            runtime_configs (dict | None): Not supported.

        Raises:
            ValueError: If an unsupported option, both ``client`` and ``api_key``, or an unsafe ``workdir``
                is given.

        """
        unsupported = {
            "image": image,
            "dockerfile": dockerfile,
            "keep_template": keep_template,
            "commit_container": commit_container,
            "runtime_configs": runtime_configs,
        }
        if active := [name for name, value in unsupported.items() if value]:
            msg = f"The Amber backend does not support: {', '.join(active)}"
            raise ValueError(msg)
        if client is not None and api_key is not None:
            msg = "Pass either client or api_key, not both"
            raise ValueError(msg)
        if container_id is not None and not container_id.strip():
            msg = "container_id must be a non-empty string"
            raise ValueError(msg)

        config = SessionConfig(
            lang=SupportedLanguage(lang),
            verbose=verbose,
            workdir=_validate_workdir(workdir or DEFAULT_AMBER_WORKDIR),
            security_policy=security_policy,
            default_timeout=default_timeout,
            execution_timeout=execution_timeout,
            session_timeout=session_timeout,
            container_id=container_id,
            skip_environment_setup=skip_environment_setup,
            encoding_errors=encoding_errors,
        )
        super().__init__(config=config, libraries=libraries)

        self.stream: bool = stream
        self.client: AmberClient | None = client
        self._owns_client: bool = client is None
        self._api_key: str | None = api_key
        self._create_options: dict[str, Any] = {
            "size": size,
            "network": network,
            "allow_hosts": allow_hosts,
            "labels": labels,
            "ttl_seconds": ttl_seconds,
        }
        self.container_api: AmberContainerAPI
        self._env: dict[str, str] = {}
        # _state_lock guards the sandbox handle and generation. _cleanup_lock serializes remote deletions.
        self._state_lock: threading.Lock = threading.Lock()
        self._cleanup_lock: threading.Lock = threading.Lock()
        # Sandboxes the session created and has not deleted yet. A failed deletion stays here for the next close().
        self._pending_deletes: list[Sandbox] = []
        # Each close() starts a new generation. A run bound to an older generation cannot use the session.
        self._generation: int = 0
        self._run_binding: threading.local = threading.local()
        # The thread that deletes the sandbox after a timeout. open() and close() wait for it.
        self._cleanup_thread: threading.Thread | None = None
        # True while open() builds the session, so that no deletion closes the client that open() uses.
        self._opening: bool = False

    @property
    def sandbox_id(self) -> str | None:
        """Return the ID of the open Amber sandbox, or None if the session is closed."""
        return self.container.id if self.container is not None else None

    def open(self) -> None:
        r"""Create or attach to the sandbox, prepare the workdir and set up the language environment.

        If any step fails, the session closes: it tries to delete a sandbox that it created, or detaches from an
        attached one. Calling ``open()`` on an open session does nothing, so it never replaces the session's sandbox.

        Raises:
            ContainerError: If the existing sandbox cannot be reached or the workdir cannot be created.
            NotOpenSessionError: If the session was closed, for example by its timer, before ``open()`` finished.

        """
        if self.is_open and self.container is not None:
            return
        # Finish a deletion left by an earlier close() or timeout first, so that it cannot close the client in use.
        self._join_cleanup()
        self._delete_pending()
        with self._state_lock:
            self._opening = True
            generation = self._generation
        try:
            if self.client is None:
                self.client = AmberClient(api_key=self._api_key)
            self.container_api = AmberContainerAPI(self.client)

            if self.using_existing_container:
                sandbox = self._connect_to_existing_container(cast("str", self.config.container_id))
            else:
                sandbox = self.container_api.create_container(self._create_options)
                self._log(f"Created Amber sandbox {sandbox.id}")
            self._publish(sandbox, generation)

            # The session timer starts after the sandbox handle is set, so a timer that fires has a sandbox to delete.
            super().open()
            self._prepare_workdir()
            self.environment_setup()
            self._finish_open(generation)
        except BaseException:
            with self._state_lock:
                self._opening = False
            self.close()
            raise

    def _finish_open(self, generation: int) -> None:
        """End ``open()`` if the session was not closed since it started.

        Raises:
            NotOpenSessionError: If the session was closed meanwhile, for example by its timer during the last
                setup command.

        """
        with self._state_lock:
            if self._generation != generation:
                raise NotOpenSessionError
            self._opening = False

    def _publish(self, sandbox: Any, generation: int) -> None:
        """Make ``sandbox`` the session's sandbox if the session was not closed since ``open()`` started.

        Raises:
            NotOpenSessionError: If the session was closed meanwhile. A created sandbox is queued for deletion, and
                an attached one is detached.

        """
        with self._state_lock:
            if self._generation == generation:
                self.container = sandbox
                return
            if not self.using_existing_container:
                self._pending_deletes.append(sandbox)
        if self.using_existing_container:
            self._detach(sandbox)
        raise NotOpenSessionError

    def close(self) -> None:
        r"""Delete a sandbox that the session created, or detach from an existing one.

        Safe to call more than once and from any thread. If a deletion fails, the session keeps the sandbox and
        tries again on the next ``close()``. An owned client stays open until no deletion is left.
        """
        self._invalidate()
        self._join_cleanup()
        self._delete_pending()

    def _start_session_timer(self) -> None:
        """Start the session timer. When it fires, it closes only the sandbox that was open when it started."""
        self._session_start_time = time.time()
        timeout = self.config.session_timeout
        if not timeout:
            return
        generation = self._generation

        def expire() -> None:
            self._log(f"Session timed out after {timeout} seconds", "warning")
            if self._invalidate(generation):
                self._delete_pending()

        self._session_timer = threading.Timer(timeout, expire)
        self._session_timer.daemon = True
        self._session_timer.start()

    def _join_cleanup(self) -> None:
        """Wait for the deletion that a timeout started, if it still runs."""
        with self._state_lock:
            thread = self._cleanup_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def _invalidate(self, generation: int | None = None) -> bool:
        """Close the session to new work at once, and queue a sandbox that the session created for deletion.

        Args:
            generation: If given, do nothing unless the session is still in this generation.

        Returns:
            bool: True if the session had a sandbox.

        """
        with self._state_lock:
            if generation is not None and generation != self._generation:
                return False
            super().close()
            self._generation += 1
            sandbox, self.container = self.container, None
            if sandbox is not None and not self.using_existing_container:
                self._pending_deletes.append(sandbox)
        if sandbox is not None and self.using_existing_container:
            self._detach(sandbox)
        return sandbox is not None

    def _detach(self, sandbox: Any) -> None:
        """Release the local connections to an attached sandbox, which keeps running."""
        try:
            sandbox.close()
            self._log(f"Detached from Amber sandbox {sandbox.id}")
        except Exception as e:  # noqa: BLE001 - cleanup must not mask the original error
            self.logger.warning("Could not detach from Amber sandbox %s: %s", sandbox.id, e)

    def _delete_pending(self) -> None:
        """Delete the queued sandboxes. Then close an owned client if the session does not need it any more."""
        with self._cleanup_lock:
            with self._state_lock:
                pending, self._pending_deletes = self._pending_deletes, []
            failed: list[Sandbox] = []
            for sandbox in pending:
                try:
                    self.container_api.stop_container(sandbox)
                    self._log(f"Deleted Amber sandbox {sandbox.id}")
                except AmberNotFoundError:
                    self._log(f"Amber sandbox {sandbox.id} was already deleted")
                except Exception as e:  # noqa: BLE001 - cleanup must not mask the original error
                    self.logger.warning("Could not delete Amber sandbox %s: %s. close() tries again.", sandbox.id, e)
                    failed.append(sandbox)
            client = None
            with self._state_lock:
                self._pending_deletes[:0] = failed
                if self._owns_client and self.container is None and not self._pending_deletes and not self._opening:
                    client, self.client = self.client, None
            if client is not None:
                client.close()

    def _work_state(self) -> tuple[Any, int]:
        """Return the open sandbox and the generation that work in this thread uses.

        Raises:
            NotOpenSessionError: If the session has no sandbox, or the calling thread belongs to a run that started
                before the last close.

        """
        with self._state_lock:
            bound = getattr(self._run_binding, "generation", None)
            if self.container is None or (bound is not None and bound != self._generation):
                raise NotOpenSessionError
            return self.container, self._generation

    def _sandbox_for_work(self) -> Any:
        """Return the open sandbox for a command or a copy.

        Raises:
            NotOpenSessionError: If the session has no sandbox, or the calling run started before the last close.

        """
        return self._work_state()[0]

    def _execute_with_timeout(
        self, func: Any, *args: Any, timeout: float | None = None, force_kill_on_timeout: bool = True, **kwargs: Any
    ) -> Any:
        """Run the work bound to the session's current sandbox.

        Work that goes on after a timeout cannot use the session again, also after the session reopens. A run
        started from a thread of an older run, such as an output callback, raises ``NotOpenSessionError``. On a
        timeout, the session closes at once and deletes the sandbox in the background.
        """
        _, generation = self._work_state()

        def bound(*inner_args: Any, **inner_kwargs: Any) -> Any:
            previous = getattr(self._run_binding, "generation", None)
            self._run_binding.generation = generation
            try:
                return func(*inner_args, **inner_kwargs)
            finally:
                self._run_binding.generation = previous

        try:
            return super()._execute_with_timeout(bound, *args, timeout=timeout, force_kill_on_timeout=False, **kwargs)
        except SandboxTimeoutError:
            # BaseSession.run() calls _handle_timeout() next. It must close this generation, not a later one.
            self._run_binding.timed_out = generation
            if force_kill_on_timeout:
                self._expire(generation)
            raise

    def _expire(self, generation: int | None = None) -> None:
        """Close the session at once, and delete its sandbox in a background thread."""
        if self._invalidate(generation):
            thread = threading.Thread(target=self._delete_pending, name="amber-timeout-cleanup")
            thread.start()
            with self._state_lock:
                self._cleanup_thread = thread

    def _runtime_path(self, path: str) -> str:
        """Return a sandbox path. A relative path is taken from the workdir.

        Raises:
            ValueError: If the path is empty.
            SecurityError: If the path contains '..'.

        """
        if not path:
            msg = "Sandbox path cannot be empty"
            raise ValueError(msg)
        posix = PurePosixPath(self._validate_container_path(path))
        return str(posix if posix.is_absolute() else PurePosixPath(self.config.workdir) / posix)

    def copy_to_runtime(self, src: str, dest: str) -> None:
        """Copy a local file or directory into the sandbox. A relative ``dest`` is taken from the workdir.

        Raises:
            FileNotFoundError: If ``src`` does not exist.
            NotOpenSessionError: If the session closed while the parent directory was made.
            SecurityError: If ``dest`` contains '..'.

        """
        sandbox = self._sandbox_for_work()
        dest = self._runtime_path(dest)
        src_path = Path(src)
        if not (src_path.is_file() or src_path.is_dir()):
            msg = f"Source path {src} does not exist or is not accessible"
            raise FileNotFoundError(msg)
        if self.verbose:
            self.logger.info("Copying %s to %s", src, dest)
        self._make_directory(sandbox, str(PurePosixPath(dest).parent))
        if self._sandbox_for_work() is not sandbox:
            raise NotOpenSessionError
        self.container_api.copy_to_container(sandbox, src, dest)

    def copy_from_runtime(self, src: str, dest: str) -> None:
        """Copy a sandbox file or directory to ``dest``. A relative ``src`` is taken from the workdir.

        Raises:
            FileNotFoundError: If ``src`` does not exist in the sandbox.

        """
        sandbox = self._sandbox_for_work()
        src = self._runtime_path(src)
        if self.verbose:
            self.logger.info("Copying %s to %s", src, dest)
        bits, stat = self.container_api.copy_from_container(sandbox, src)
        if not stat.get("size", 0):
            msg = f"File {src} not found in container"
            raise FileNotFoundError(msg)
        self._extract_archive_safely(bits, dest)

    def _prepare_workdir(self) -> None:
        """Create the workdir and session bin directory, and build the command environment."""
        bin_dir = f"{self.config.workdir}/{AMBER_BIN_DIR_NAME}"
        sandbox = self._sandbox_for_work()
        _, result = self.container_api.execute_command(sandbox, ["sh", "-c", _PREPARE_SCRIPT, "sh", bin_dir])
        if not result.ok:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            msg = (
                f"Could not create workdir {self.config.workdir} in Amber sandbox {sandbox.id}: {detail}. "
                f"Commands run as a non-root user. Use a writable workdir such as {DEFAULT_AMBER_WORKDIR}."
            )
            raise ContainerError(msg)
        sandbox_path = result.stdout.decode("utf-8", errors="replace")
        self._env = {
            "PATH": f"{bin_dir}:{sandbox_path}" if sandbox_path else bin_dir,
            "PYTHONUNBUFFERED": "1",
        }

    @property
    def _offline(self) -> bool:
        """Return True if the open sandbox reports that it has no network."""
        return bool(self._sandbox_for_work().info.network == "none")

    def environment_setup(self) -> None:
        r"""Set up the language environment.

        In a sandbox without network, Python setup creates the virtual environment but skips the pip upgrade,
        which can only wait for network timeouts there.
        """
        offline_python = (
            self._offline
            and self.language_handler.name == SupportedLanguage.PYTHON
            and not self.using_existing_container
            and not self.config.skip_environment_setup
        )
        if not offline_python:
            super().environment_setup()
            return
        result = self.execute_commands([
            (f"python -m venv --system-site-packages {self._python_env_dir}", None),
            (f"mkdir -p {self._python_pip_cache_dir}", None),
        ])
        if result.exit_code:
            detail = (result.stderr or result.stdout).strip()
            msg = f"Could not set up the Python environment in Amber sandbox {self.sandbox_id}: {detail}"
            raise ContainerError(msg)
        self.install(self._initial_libraries)

    def install(self, libraries: list[str] | None = None) -> None:
        r"""Install libraries in the sandbox.

        Raises:
            ValueError: If libraries are requested in a sandbox without network.

        """
        if libraries and self._offline:
            msg = "Library installation needs network; create the session with network='trusted' or 'public'"
            raise ValueError(msg)
        super().install(libraries)

    def execute_command(
        self,
        command: str,
        workdir: str | None = None,
        on_stdout: StreamCallback | None = None,
        on_stderr: StreamCallback | None = None,
    ) -> ConsoleOutput:
        r"""Run a shell command in the sandbox.

        The command runs through ``sh -c`` as the sandbox user. If ``workdir`` is None, it runs in the
        user's home directory. Callbacks receive decoded output as it arrives.

        Args:
            command (str): The shell command to run.
            workdir (str | None): Directory to run the command in.
            on_stdout (StreamCallback | None): Callback for stdout chunks.
            on_stderr (StreamCallback | None): Callback for stderr chunks.

        Returns:
            ConsoleOutput: Exit code, stdout and stderr. A command that the sandbox stops for running too long
                gives exit code 124, and one ended by a signal gives 128 plus the signal number.

        """
        if not command:
            raise CommandEmptyError
        sandbox = self._sandbox_for_work()

        if self.verbose:
            self.logger.info("Executing command: %s", command)

        decoders = [
            _StreamDecoder(callback, self.config.encoding_errors, self.logger.warning) if callback else None
            for callback in (on_stdout, on_stderr)
        ]
        exit_code, result = self.container_api.execute_command(
            sandbox,
            command,
            workdir=workdir,
            env=self._env,
            on_stdout=decoders[0],
            on_stderr=decoders[1],
        )
        # Check for dropped output first: flushing a cut-off character in strict mode would hide this error.
        if result.dropped_bytes:
            msg = f"Incomplete output: the sandbox dropped {result.dropped_bytes} bytes of the command's output"
            raise ContainerError(msg)
        for decoder in decoders:
            if decoder is not None:
                decoder.flush()

        stdout, stderr = self._process_non_stream_output(result)
        if self.verbose:
            if stdout:
                self.logger.info("STDOUT: %s", stdout)
            if stderr:
                self.logger.error("STDERR: %s", stderr)
        return ConsoleOutput(exit_code=exit_code, stdout=stdout, stderr=stderr)

    def _process_non_stream_output(self, output: Any) -> tuple[str, str]:
        """Decode the collected stdout and stderr of an Amber command."""
        return (
            output.stdout.decode("utf-8", errors=self.config.encoding_errors),
            output.stderr.decode("utf-8", errors=self.config.encoding_errors),
        )

    def _process_stream_output(
        self,
        output: Any,
        on_stdout: StreamCallback | None = None,  # noqa: ARG002 - callbacks already ran during the command
        on_stderr: StreamCallback | None = None,  # noqa: ARG002
    ) -> tuple[str, str]:
        """Decode output collected while it streamed to the callbacks."""
        return self._process_non_stream_output(output)

    def _ensure_directory_exists(self, path: str) -> None:
        """Create a directory in the sandbox without a shell."""
        self._make_directory(self._sandbox_for_work(), path)

    def _make_directory(self, sandbox: Any, path: str) -> None:
        """Create a directory in the given sandbox without a shell."""
        exit_code, result = self.container_api.execute_command(sandbox, ["mkdir", "-p", "--", path])
        if exit_code != 0:
            error = result.stderr.decode("utf-8", errors="replace").strip()
            self._log(f"Failed to create directory {path}: {error}", "error")

    def _ensure_ownership(self, paths: list[str]) -> None:
        """Do nothing: commands and copies run as the same sandbox user, so copied files already belong to it."""

    def get_archive(self, path: str) -> tuple[bytes, dict]:
        """Return a tar archive of a sandbox path for the artifact handlers.

        If the sandbox dropped part of the archive, a warning is logged and the result is empty, so that the plot
        reader skips that plot and the run still returns its output. ``copy_from_runtime()`` raises instead.
        """
        sandbox = self._sandbox_for_work()
        try:
            return self.container_api.copy_from_container(sandbox, path)
        except ContainerError as e:  # copy_from_container raises ContainerError only for an incomplete archive
            self.logger.warning("Skipping %s: %s", path, e)
            return b"", {}

    def _handle_timeout(self) -> None:
        """Close the session at once, and delete its sandbox in a background thread.

        Deleting the sandbox stops the command that timed out. The caller gets the timeout without waiting for the
        deletion. A later ``close()`` or ``open()`` waits for that deletion, and tries again if it failed. After a
        timed-out run in this thread, only that run's generation is closed, so a session reopened meanwhile stays open.
        """
        generation = getattr(self._run_binding, "timed_out", None)
        self._run_binding.timed_out = None
        self._expire(generation)

    def _connect_to_existing_container(self, container_id: str) -> Any:
        """Return a handle to an existing Amber sandbox.

        Raises:
            ContainerError: If the sandbox cannot be found or reached.

        """
        try:
            sandbox = self.container_api.client.get(container_id)
        except AmberError as e:
            msg = f"Could not attach to Amber sandbox {container_id}: {e}"
            raise ContainerError(msg) from e
        self._log(f"Attached to Amber sandbox {container_id}")
        return sandbox
