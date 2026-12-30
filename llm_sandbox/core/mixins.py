"""Mixins for common functionality."""

import io
import tarfile
import threading
import time
from abc import abstractmethod
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from types import TracebackType

from llm_sandbox.data import ConsoleOutput, StreamCallback
from llm_sandbox.exceptions import CommandEmptyError, NotOpenSessionError, SandboxTimeoutError, SecurityError

CLEANUP_THREAD_TIMEOUT = 0.1
EXIT_CODE_POLL_INTERVAL = 0.05


class StreamedOutput:
    """Output of a command that may still be running, together with a way to get its exit code."""

    def __init__(self, chunks: Iterator[Any], inspect: Callable[[], dict[str, Any]]) -> None:
        """Initialize streamed output.

        Args:
            chunks: The output chunks, in the order the command writes them.
            inspect: Returns the engine's current state of the command, with ``Running`` and ``ExitCode``.

        """
        self._chunks = chunks
        self._inspect = inspect

    def __iter__(self) -> Iterator[Any]:
        """Iterate over the output chunks."""
        return self._chunks

    def wait(self, is_session_open: Callable[[], bool]) -> int:
        """Skip the output that was not read, wait for the command to end, and return its exit code.

        Args:
            is_session_open: Tells whether the session still uses the container of this command.

        Raises:
            NotOpenSessionError: If the session was closed, for example after a timeout, before the command ended.

        """
        for _ in self._chunks:
            pass

        # A command can close its output before it ends.
        while (state := self._inspect()).get("Running"):
            if not is_session_open():
                raise NotOpenSessionError
            time.sleep(EXIT_CODE_POLL_INTERVAL)
        return state.get("ExitCode") or 0


@runtime_checkable
class ContainerAPI(Protocol):
    """Protocol for container operations."""

    def create_container(self, config: Any) -> Any:
        """Create container."""
        ...

    def start_container(self, container: Any) -> None:
        """Start container."""
        ...

    def stop_container(self, container: Any) -> None:
        """Stop container."""
        ...

    def execute_command(self, container: Any, command: str, **kwargs: Any) -> tuple[int, Any]:
        """Execute command in container."""
        ...

    def copy_to_container(self, container: Any, src: str, dest: str, **kwargs: Any) -> None:
        """Copy file to container."""
        ...

    def copy_from_container(self, container: Any, src: str, **kwargs: Any) -> tuple[bytes, dict]:
        """Copy file from container."""
        ...


class TimeoutMixin:
    """Mixin for timeout functionality."""

    logger: Any

    def _execute_with_timeout(
        self, func: Any, *args: Any, timeout: float | None = None, force_kill_on_timeout: bool = True, **kwargs: Any
    ) -> Any:
        """Execute a function with timeout monitoring.

        Uses threading-based timeout that works in all contexts with proper cleanup:
        - Main thread
        - Worker threads
        - Async contexts (asyncio.run_in_executor)
        - Any other execution context
        - Includes thread cleanup to prevent resource leaks

        **Thread Limitation**: This implementation cannot forcefully terminate running threads.
        If the operation involves long-running C extensions or I/O-bound code, the daemon
        thread may continue executing in the background even after timeout. True cancellation
        is achieved at the container level via `_handle_timeout()` which kills/stops the
        entire container process.

        Args:
            func: The function to execute
            timeout: Timeout in seconds
            force_kill_on_timeout: If True, calls `_handle_timeout()` directly on timeout
                for immediate container-level cancellation. Use with caution as this
                terminates the entire container.
            *args: Arguments to pass to the function
            **kwargs: Keyword arguments to pass to the function

        Returns:
            The result from the function execution

        Raises:
            SandboxTimeoutError: If the function execution times out. The calling code
                should handle this by invoking container-level cleanup via `_handle_timeout()`.

        """
        if timeout is None:
            return func(*args, **kwargs)

        result: list[Any] = [None]
        exception_info: list[tuple[type[BaseException], BaseException, TracebackType | Any] | None] = [None]
        completed = threading.Event()

        def target() -> None:
            try:
                result[0] = func(*args, **kwargs)
            except BaseException as e:  # noqa: BLE001 # NOSONAR
                exception_info[0] = (type(e), e, e.__traceback__)
            finally:
                completed.set()

        thread = threading.Thread(target=target, daemon=True)
        thread.start()

        try:
            # Wait for completion or timeout
            if not completed.wait(timeout):
                msg = f"Operation timed out after {timeout} seconds"

                # Optional: Force container-level kill for true cancellation
                handler = getattr(self, "_handle_timeout", None)
                if force_kill_on_timeout and callable(handler):

                    def cleanup_async() -> None:
                        try:
                            handler()  # pyright: ignore[reportAttributeAccess]
                        except Exception:  # noqa: BLE001
                            self.logger.warning("Failed to cleanup container after timeout")

                    # Run cleanup in a separate daemon thread to avoid blocking
                    cleanup_thread = threading.Thread(target=cleanup_async, daemon=True)
                    cleanup_thread.start()

                raise SandboxTimeoutError(msg, timeout_duration=timeout)

            if exception_info[0]:
                _, exc_value, exc_traceback = exception_info[0]
                raise exc_value.with_traceback(exc_traceback)

            return result[0]
        finally:
            # Best-effort thread cleanup to prevent resource leaks
            # This will reclaim finished threads promptly
            with suppress(Exception):
                thread.join(
                    timeout=0.0 if completed.is_set() else CLEANUP_THREAD_TIMEOUT
                )  # Non-blocking join for cleanup


class FileOperationsMixin:
    """Mixin for file operations."""

    container_api: ContainerAPI
    container: Any
    verbose: bool
    logger: Any

    @staticmethod
    def _validate_container_path(path: str) -> str:
        """Validate and normalize a container destination path.

        Ensures the path does not contain path traversal sequences (e.g., '..').

        Args:
            path: The container path to validate.

        Returns:
            The normalized path string.

        Raises:
            SecurityError: If the path contains traversal sequences.

        """
        normalized = PurePosixPath(path)
        # Check for '..' in path components
        if ".." in normalized.parts:
            msg = f"Path traversal detected in container path: {path}"
            raise SecurityError(msg)
        return str(normalized)

    def copy_to_runtime(self, src: str, dest: str) -> None:
        """Copy file to runtime with common validation."""
        if not self.container:
            raise NotOpenSessionError

        dest = self._validate_container_path(dest)

        src_path = Path(src)
        if not (src_path.exists() and (src_path.is_file() or src_path.is_dir())):
            msg = f"Source path {src} does not exist or is not accessible"
            raise FileNotFoundError(msg)

        if self.verbose:
            self.logger.info("Copying %s to %s", src, dest)

        dest_dir = str(PurePosixPath(dest).parent)
        if dest_dir:
            self._ensure_directory_exists(dest_dir)

        self.container_api.copy_to_container(self.container, src, dest)
        self._ensure_ownership([dest])

    def copy_from_runtime(self, src: str, dest: str) -> None:
        """Copy file from runtime with common security filtering."""
        if not self.container:
            raise NotOpenSessionError

        if self.verbose:
            self.logger.info("Copying %s to %s", src, dest)

        bits, _ = self.container_api.copy_from_container(self.container, src)
        if not bits:
            msg = f"File {src} not found in container"
            raise FileNotFoundError(msg)

        self._extract_archive_safely(bits, dest)

    def _extract_archive_safely(self, bits: bytes, dest: str) -> None:
        """Extract tar archive with security filtering and consistent structure."""
        # Extraction filters are backported to maintained Python 3.10/3.11 builds.
        # Never fall back to fully trusted extraction on an older installation.
        if not hasattr(tarfile, "data_filter"):
            msg = "Safe archive extraction requires a Python build with the tarfile data filter; update Python"
            raise SecurityError(msg)

        tarstream = io.BytesIO(bits)
        with tarfile.open(fileobj=tarstream, mode="r") as tar:
            safe_members = self._filter_safe_members(tar.getmembers())

            if not safe_members:
                msg = "No safe content found in archive"
                raise FileNotFoundError(msg)

            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            extract_path = self._determine_extract_path(safe_members, dest)

            for member in safe_members:
                try:
                    # Explicitly sanitize permissions and ownership on every Python
                    # version, including when the process-wide default is overridden.
                    tar.extract(member, path=extract_path, filter=tarfile.data_filter)
                except tarfile.FilterError as exc:
                    msg = f"Unsafe archive member: {member.name}"
                    raise SecurityError(msg) from exc

    def _filter_safe_members(self, members: list[Any]) -> list[Any]:
        """Exclude unsafe paths and links, and reject unsupported file types."""
        safe_members = []
        for member in members:
            if self._is_unsafe_path(member.name):
                if self.verbose:
                    self.logger.warning("Skipping unsafe path: %s", member.name)
                continue
            if self._is_symlink(member):
                if self.verbose:
                    self.logger.warning("Skipping symlink: %s", member.name)
                continue
            if not (member.isfile() or member.isdir()):
                msg = f"Unsupported archive member type: {member.name}"
                raise SecurityError(msg)
            safe_members.append(member)
        return safe_members

    def _is_unsafe_path(self, path: str) -> bool:
        """Check if a path is unsafe (absolute or contains path traversal)."""
        return path.startswith("/") or ".." in path

    def _is_symlink(self, member: Any) -> bool:
        """Check if a tar member is a symlink."""
        return bool(member.issym() or member.islnk())

    def _determine_extract_path(self, safe_members: list[Any], dest: str) -> str:
        """Determine the extraction path based on content type."""
        # Handle single file case
        if len(safe_members) == 1 and safe_members[0].isfile():
            safe_members[0].name = Path(dest).name
            return str(Path(dest).parent)
        # Handle directory case - extract to destination preserving structure
        return str(dest)

    @abstractmethod
    def _ensure_directory_exists(self, path: str) -> None:
        """Ensure directory exists - backend specific."""
        ...

    @abstractmethod
    def _ensure_ownership(self, paths: list[str]) -> None:
        """Ensure correct ownership - backend specific."""
        ...


class CommandExecutionMixin:
    """Mixin for command execution."""

    container_api: ContainerAPI
    container: Any
    verbose: bool
    logger: Any
    stream: bool

    def execute_command(
        self,
        command: str,
        workdir: str | None = None,
        on_stdout: StreamCallback | None = None,
        on_stderr: StreamCallback | None = None,
    ) -> ConsoleOutput:
        """Execute command with common logic.

        Args:
            command: The command to execute.
            workdir: Optional working directory for the command.
            on_stdout: Optional callback invoked with each decoded stdout chunk in real time.
            on_stderr: Optional callback invoked with each decoded stderr chunk in real time.

        Returns:
            ConsoleOutput with the accumulated stdout, stderr, and exit code.

        """
        if not command:
            raise CommandEmptyError

        if not self.container:
            raise NotOpenSessionError

        if self.verbose:
            self.logger.info("Executing command: %s", command)

        # When callbacks are provided, force streaming mode so chunks arrive incrementally.
        effective_stream = self.stream or (on_stdout is not None) or (on_stderr is not None)

        container = self.container
        exit_code, output = self.container_api.execute_command(
            container, command, workdir=workdir, stream=effective_stream
        )

        stdout, stderr = self._process_output(output, effective_stream, on_stdout=on_stdout, on_stderr=on_stderr)

        # A streamed command is still running when execute_command returns, so its exit code comes last.
        if isinstance(output, StreamedOutput):
            exit_code = output.wait(lambda: self.container is container)

        if self.verbose:
            if stdout:
                self.logger.info("STDOUT: %s", stdout)
            if stderr:
                self.logger.error("STDERR: %s", stderr)

        return ConsoleOutput(exit_code=exit_code or 0, stdout=stdout, stderr=stderr)

    def _process_output(
        self,
        output: Any,
        is_stream: bool | None = None,
        on_stdout: StreamCallback | None = None,
        on_stderr: StreamCallback | None = None,
    ) -> tuple[str, str]:
        """Process command output - backend specific implementation."""
        stream_mode = is_stream if is_stream is not None else self.stream
        if not stream_mode:
            return self._process_non_stream_output(output)
        return self._process_stream_output(output, on_stdout=on_stdout, on_stderr=on_stderr)

    @abstractmethod
    def _process_non_stream_output(self, output: Any) -> tuple[str, str]:
        """Process non-streaming output."""
        ...

    @abstractmethod
    def _process_stream_output(
        self,
        output: Any,
        on_stdout: StreamCallback | None = None,
        on_stderr: StreamCallback | None = None,
    ) -> tuple[str, str]:
        """Process streaming output."""
        ...
