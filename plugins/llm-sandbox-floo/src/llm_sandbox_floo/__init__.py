"""Floo backend plugin for LLM Sandbox.

This is a community plugin in the sense of ``INTEGRATIONS.md``: Floo is a
commercial, hosted code-execution service, so it does not belong in core. The
package depends on ``llm-sandbox`` (it is not a fork or a vendored copy),
depends on the ``floo-sandbox`` Python SDK published by Floo, and registers a
``floo`` backend through the public ``register_backend`` interface, so once it
is installed and imported the backend is selectable like any built-in one:

```python
import llm_sandbox_floo  # noqa: F401  (importing registers the backend)

from llm_sandbox import SandboxSession

with SandboxSession(backend="floo", lang="python") as session:
    print(session.run("print('hello from Floo')").stdout)
```

Authentication: the Floo SDK reads its API key from ``FLOO_API_KEY``. This
plugin also accepts ``FLOO_KEY`` (the name Floo's platform documentation uses
for the same key) or an explicit ``api_key=`` session argument, and passes the
value through to the SDK's environment. No key is ever logged.
"""

import io
import os
import shlex
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

from llm_sandbox import BackendCapabilities, get_backend, register_backend
from llm_sandbox.const import SupportedLanguage
from llm_sandbox.core.config import SessionConfig
from llm_sandbox.core.session_base import BaseSession
from llm_sandbox.data import StreamCallback
from llm_sandbox.exceptions import ContainerError, UnsupportedBackendError, ValidationError
from llm_sandbox.security import SecurityPolicy

__all__ = [
    "FlooContainerAPI",
    "SandboxFlooSession",
    "register_floo_backend",
]

#: Default Floo app (in the SDK's ``App.lookup`` sense) that sandboxes are
#: created under when the caller does not name one.
DEFAULT_APP_NAME = "llm-sandbox"

#: Default sandbox lifetime in seconds when no session timeout is configured.
#: Matches the ``floo-sandbox`` SDK's own default for ``Sandbox.create``.
DEFAULT_SANDBOX_TIMEOUT = 300


def _resolve_api_key(api_key: str | None) -> None:
    """Make a Floo API key visible to the ``floo-sandbox`` SDK.

    The SDK reads ``FLOO_API_KEY`` (and optionally ``FLOO_ORG_ID`` /
    ``FLOO_API_URL``) from the environment. An explicit ``api_key`` wins, then
    an existing ``FLOO_API_KEY``, then ``FLOO_KEY``. The value is only placed
    in this process's environment for the SDK to pick up; it is never logged
    or stored by this plugin.
    """
    if api_key:
        os.environ["FLOO_API_KEY"] = api_key
    elif not os.environ.get("FLOO_API_KEY") and os.environ.get("FLOO_KEY"):
        os.environ["FLOO_API_KEY"] = os.environ["FLOO_KEY"]


class FlooContainerAPI:
    """Floo implementation of the ``ContainerAPI`` protocol.

    Wraps one ``floo_sandbox.Sandbox``. Command execution goes through
    ``Sandbox.exec("sh", "-c", ...)`` and returns the same
    ``(exit_code, (stdout_bytes, stderr_bytes))`` shape the Docker backend's
    demuxed output uses, so the shared session mixins work unchanged. File
    copies go through ``Sandbox.filesystem``; ``copy_from_container`` returns
    a tar archive, matching the Docker ``get_archive`` contract that
    ``FileOperationsMixin.copy_from_runtime`` expects.
    """

    def __init__(self, sandbox: Any, stream: bool = False) -> None:
        """Bind the API adapter to a created Floo sandbox."""
        self.sandbox = sandbox
        self.stream = stream

    def create_container(self, config: Any) -> Any:
        """Not used: Floo sandboxes are created by the session's ``open()``."""
        msg = "Floo sandboxes are created by SandboxFlooSession.open(), not create_container()"
        raise ContainerError(msg)

    def start_container(self, container: Any) -> None:
        """Not used: a created Floo sandbox is already running."""

    def stop_container(self, container: Any) -> None:
        """Terminate the Floo sandbox."""
        self.sandbox.terminate()

    def execute_command(self, container: Any, command: str, **kwargs: Any) -> tuple[int, Any]:
        """Execute ``command`` in the Floo sandbox via ``sh -c``."""
        process = self.sandbox.exec("sh", "-c", command, workdir=kwargs.get("workdir"))
        stdout = process.stdout.read()
        stderr = process.stderr.read()
        exit_code = process.wait()
        return exit_code or 0, (
            stdout.encode("utf-8") if isinstance(stdout, str) else stdout,
            stderr.encode("utf-8") if isinstance(stderr, str) else stderr,
        )

    def copy_to_container(self, container: Any, src: str, dest: str, **_kwargs: Any) -> None:
        """Copy a local file (or directory tree) into the Floo sandbox."""
        src_path = Path(src)
        if src_path.is_dir():
            for local_file in sorted(p for p in src_path.rglob("*") if p.is_file()):
                remote = PurePosixPath(dest, *local_file.relative_to(src_path).parts).as_posix()
                self.sandbox.filesystem.write_bytes(local_file.read_bytes(), remote)
        else:
            self.sandbox.filesystem.write_bytes(src_path.read_bytes(), dest)

    def copy_from_container(self, container: Any, src: str, **_kwargs: Any) -> tuple[bytes, dict]:
        """Copy a file out of the Floo sandbox as a tar archive."""
        data = self.sandbox.filesystem.read_bytes(src)
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            info = tarfile.TarInfo(name=PurePosixPath(src).name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        return buffer.getvalue(), {"size": len(data)}


class SandboxFlooSession(BaseSession):
    """Sandbox session implemented on Floo's hosted sandboxes.

    Modeled on ``SandboxDockerSession``: same constructor arguments, same
    ``SessionConfig``, same mixin contract. The differences are the ones the
    Floo service imposes: there is no image to pull or Dockerfile to build
    (``image`` names a registry image for the sandbox, or the SDK's default
    Debian image is used), no daemon, and the sandbox is terminated rather
    than stopped/removed on close.
    """

    def __init__(
        self,
        api_key: str | None = None,
        app_name: str = DEFAULT_APP_NAME,
        image: str | None = None,
        lang: str = SupportedLanguage.PYTHON,
        verbose: bool = False,
        stream: bool = False,
        runtime_configs: dict | None = None,
        workdir: str = "/sandbox",
        security_policy: SecurityPolicy | None = None,
        default_timeout: float | None = None,
        execution_timeout: float | None = None,
        session_timeout: float | None = None,
        container_id: str | None = None,
        skip_environment_setup: bool = False,
        encoding_errors: str = "strict",
        **kwargs: Any,
    ) -> None:
        """Initialize a Floo session.

        Args:
            api_key: Floo API key. Defaults to the ``FLOO_API_KEY`` (or
                ``FLOO_KEY``) environment variable, read by the Floo SDK.
            app_name: Name of the Floo app sandboxes are created under
                (looked up with ``create_if_missing=True``).
            image: Optional registry image for the sandbox, e.g.
                ``"python:3.12-slim"``. If None, the Floo SDK's default
                Debian image is used.
            lang: The language to use.
            verbose: Whether to enable verbose output.
            stream: Whether to stream output (output is collected and then
                delivered to the stream callbacks; see
                ``_process_stream_output``).
            runtime_configs: Additional runtime configurations. A dict-valued
                ``"environment"`` entry is passed as the sandbox's env.
            workdir: The working directory inside the sandbox.
            security_policy: The security policy to use.
            default_timeout: The default timeout to use.
            execution_timeout: The execution timeout to use.
            session_timeout: The session timeout to use; also the Floo
                sandbox lifetime, in seconds.
            container_id: ID of an existing Floo sandbox to connect to.
            skip_environment_setup: Skip language-specific environment setup.
            encoding_errors: Error handling for decoding command output.
            **kwargs: Additional keyword arguments passed to ``BaseSession``.

        Raises:
            ValidationError: If ``dockerfile`` is passed; the Floo backend
                has no Dockerfile build step.

        """
        if kwargs.get("dockerfile"):
            msg = "The Floo backend does not build Dockerfiles; pass a registry image via 'image' instead"
            raise ValidationError(msg)

        config = SessionConfig(
            image=image,
            lang=SupportedLanguage(lang.upper()),
            verbose=verbose,
            workdir=workdir,
            runtime_configs=runtime_configs or {},
            security_policy=security_policy,
            default_timeout=default_timeout,
            execution_timeout=execution_timeout,
            session_timeout=session_timeout,
            container_id=container_id,
            skip_environment_setup=skip_environment_setup,
            encoding_errors=encoding_errors,  # type: ignore[arg-type]
        )
        super().__init__(config=config, **kwargs)

        _resolve_api_key(api_key)
        self.app_name = app_name
        self.stream: bool = stream
        self.container_api: FlooContainerAPI  # bound in open()

    # -- ContainerAPI plumbing -------------------------------------------------

    def _ensure_directory_exists(self, path: str) -> None:
        """Ensure the directory exists inside the Floo sandbox."""
        result = self.container_api.execute_command(self.container, f"mkdir -p {shlex.quote(path)}")
        if result[0] != 0:
            stdout_output, stderr_output = self._process_non_stream_output(result[1])
            self._log(f"Failed to create directory {path}: {stderr_output or stdout_output}", "error")

    def _ensure_ownership(self, paths: list[str]) -> None:
        """No-op: everything in a Floo sandbox runs as root."""

    def _process_non_stream_output(self, output: Any) -> tuple[str, str]:
        """Decode the ``(stdout_bytes, stderr_bytes)`` pair from Floo exec."""
        stdout_output = ""
        stderr_output = ""
        if isinstance(output, tuple) and len(output) == 2:  # noqa: PLR2004
            stdout_data, stderr_data = output
            if stdout_data:
                stdout_output = stdout_data.decode("utf-8", errors=self.config.encoding_errors)
            if stderr_data:
                stderr_output = stderr_data.decode("utf-8", errors=self.config.encoding_errors)
        return stdout_output, stderr_output

    def _process_stream_output(
        self,
        output: Any,
        on_stdout: StreamCallback | None = None,
        on_stderr: StreamCallback | None = None,
    ) -> tuple[str, str]:
        """Deliver collected output to the stream callbacks.

        The ``floo-sandbox`` SDK's ``ContainerProcess`` streams are read to
        completion by ``FlooContainerAPI.execute_command``, so streaming here
        means one callback invocation per stream with the full text, rather
        than chunk-by-chunk delivery.
        """
        stdout_output, stderr_output = self._process_non_stream_output(output)
        if stdout_output and on_stdout:
            on_stdout(stdout_output)
        if stderr_output and on_stderr:
            on_stderr(stderr_output)
        return stdout_output, stderr_output

    # -- Lifecycle ---------------------------------------------------------------

    def _handle_timeout(self) -> None:
        """Terminate the Floo sandbox on timeout (unless it is not ours)."""
        if not self.using_existing_container and self.container is not None:
            try:
                self.container.terminate()
            except Exception as e:  # noqa: BLE001
                self._log(f"Error during timeout cleanup: {e}", "error")

    def _connect_to_existing_container(self, container_id: str) -> None:
        """Connect to an existing Floo sandbox by its ID."""
        import floo_sandbox

        try:
            self.container = floo_sandbox.Sandbox.from_id(container_id)
        except Exception as e:
            msg = f"Failed to connect to Floo sandbox {container_id}: {e}"
            self._log(msg, "error")
            raise ContainerError(msg) from e
        self.container_api = FlooContainerAPI(self.container, self.stream)
        self._log(f"Connected to existing Floo sandbox {container_id}")

    def open(self) -> None:
        """Create (or connect to) the Floo sandbox and set up the environment."""
        super().open()

        if self.using_existing_container and self.config.container_id:
            self._connect_to_existing_container(self.config.container_id)
        else:
            import floo_sandbox

            app = floo_sandbox.App.lookup(self.app_name, create_if_missing=True)
            floo_image = (
                floo_sandbox.Image.from_registry(self.config.image)
                if self.config.image
                else floo_sandbox.Image.debian_slim()
            )
            timeout = int(self.config.session_timeout) if self.config.session_timeout else DEFAULT_SANDBOX_TIMEOUT
            env = self.config.runtime_configs.get("environment")
            self.container = floo_sandbox.Sandbox.create(
                app=app,
                image=floo_image,
                timeout=timeout,
                env=env if isinstance(env, dict) else None,
            )
            self.container_api = FlooContainerAPI(self.container, self.stream)
            self._log(f"Created Floo sandbox {self.container.object_id}")

        # Setup environment (skipped for existing sandboxes)
        self.environment_setup()

    def close(self) -> None:
        """Terminate the Floo sandbox created by this session, if any."""
        super().close()

        if self.container is not None and not self.using_existing_container:
            try:
                self.container.terminate()
            except Exception as e:  # noqa: BLE001
                self._log(f"Error terminating Floo sandbox: {e}", "error")
        self.container = None


def _floo_factory(*args: Any, **kwargs: Any) -> BaseSession:
    """Create a Floo session, importing the plugin only when selected."""
    return SandboxFlooSession(*args, **kwargs)


def register_floo_backend() -> None:
    """Register the ``floo`` backend with LLM Sandbox (idempotent).

    Capabilities describe what the adapter can configure: the sandbox is an
    isolated remote environment (filesystem isolation), outbound network can
    be restricted by the service, and a remote service is required
    (``daemon_required``, per the field's documented meaning of "a remote
    container service or cluster API"). Pooling is not claimed: Floo sessions
    are created per session and do not implement the supplied-pool contract.
    """
    try:
        get_backend("floo")
    except UnsupportedBackendError:
        register_backend(
            "floo",
            _floo_factory,
            capabilities=BackendCapabilities(
                filesystem_isolation=True,
                network_isolation=True,
                daemon_required=True,
            ),
        )


# INTEGRATIONS.md: a plugin "registers itself through the backend entry-point
# interface". Core currently exposes that interface as ``register_backend``
# (docs/backends.md: "There is no automatic third-party plugin discovery"), so
# importing this package is the registration step.
register_floo_backend()
