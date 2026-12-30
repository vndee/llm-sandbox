import logging
import re
import shlex
import tempfile
import threading
import time
import types
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, cast

from llm_sandbox.const import SupportedLanguage
from llm_sandbox.core.config import SessionConfig
from llm_sandbox.core.mixins import CommandExecutionMixin, ContainerAPI, FileOperationsMixin, TimeoutMixin
from llm_sandbox.data import ConsoleOutput, StreamCallback
from llm_sandbox.exceptions import (
    CommandFailedError,
    LanguageHandlerNotInitializedError,
    LibraryInstallationNotSupportedError,
    NotOpenSessionError,
    SandboxTimeoutError,
    SecurityPolicyViolation,
    SecurityViolationError,
)
from llm_sandbox.language_handlers.factory import LanguageHandlerFactory
from llm_sandbox.language_handlers.runtime_context import RuntimeContext
from llm_sandbox.security import SecurityIssueSeverity, SecurityPattern, SecurityPolicy

PYTHON_VENV_DIR_NAME = ".sandbox-venv"
PYTHON_PIP_CACHE_DIR_NAME = ".sandbox-pip-cache"

# Published Python images preinstall their libraries in this environment.
PYTHON_VENV_DIR = "/tmp/venv"
PYTHON_PIP_CACHE_DIR = "/tmp/pip_cache"
PYTHON_CREATE_VENV_COMMAND = f"python -m venv --system-site-packages {PYTHON_VENV_DIR}"
PYTHON_CREATE_PIP_CACHE_COMMAND = f"mkdir -p {PYTHON_PIP_CACHE_DIR}"
PYTHON_UPGRADE_PIP_COMMAND = f"{PYTHON_VENV_DIR}/bin/pip install --upgrade pip --cache-dir {PYTHON_PIP_CACHE_DIR}"

# Run by the session's Python with the image environment as argument. The .pth file puts the image's
# libraries after the session's own ones. An image without an environment for this Python is left alone.
PYTHON_LINK_IMAGE_VENV_CODE = (
    "import os, sys, sysconfig; "
    'src = "%s/lib/python%d.%d/site-packages" % (sys.argv[1], *sys.version_info[:2]); '
    'pth = os.path.join(sysconfig.get_path("purelib"), "llm_sandbox_image.pth"); '
    'os.path.isdir(src) and open(pth, "w").write("import site; site.addsitedir(%r)" % src)'
)

GO_CREATE_MODULE_COMMAND = "go mod init sandbox"
GO_TIDY_MODULE_COMMAND = "go mod tidy"

APT_LISTS_DIR = "/var/lib/apt/lists"


class BaseSession(
    ABC,
    TimeoutMixin,
    FileOperationsMixin,
    CommandExecutionMixin,
):
    """Base session implementation with common functionality."""

    def __init__(self, config: SessionConfig, **kwargs: Any) -> None:
        """Initialize base session."""
        self.config = config
        self.verbose = config.verbose
        self.logger = logging.getLogger(__name__)

        # Store libraries from kwargs for pre-installation during environment setup
        self._initial_libraries: list[str] | None = kwargs.pop("libraries", None)

        # Configure logging if verbose is enabled
        if self.verbose and not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.DEBUG)

        # Initialize language handler
        self.language_handler = LanguageHandlerFactory.create_handler(config.lang, self.logger)

        # Session timing
        self._session_start_time: float | None = None
        self._session_timer: threading.Timer | None = None

        # Container state
        self.container: Any = None
        self.is_open = False
        self.using_existing_container = config.is_using_existing_container()

        self.container_api: ContainerAPI

        workdir_path = Path(self.config.workdir)
        self._python_env_dir = (workdir_path / PYTHON_VENV_DIR_NAME).as_posix()
        self._python_pip_cache_dir = (workdir_path / PYTHON_PIP_CACHE_DIR_NAME).as_posix()

        # Pristine snapshot of the caller's security policy, taken lazily so that
        # restricted-module patterns are derived fresh on every check instead of
        # accumulating on (or leaking into) the caller's SecurityPolicy object.
        self._base_security_policy: SecurityPolicy | None = None

    def _log(self, message: str, level: str = "info") -> None:
        """Log message if verbose."""
        if self.verbose:
            getattr(self.logger, level)(message)

    def _check_session_timeout(self) -> None:
        """Check if session has exceeded maximum lifetime."""
        if self.config.session_timeout and self._session_start_time:
            elapsed = time.time() - self._session_start_time
            if elapsed > self.config.session_timeout:
                msg = f"Session exceeded maximum lifetime of {self.config.session_timeout} seconds"
                raise SandboxTimeoutError(msg)

    def _start_session_timer(self) -> None:
        """Start session timeout timer."""
        self._session_start_time = time.time()

        if self.config.session_timeout:

            def timeout_handler() -> None:
                self._log(f"Session timed out after {self.config.session_timeout} seconds", "warning")
                try:
                    self.close()
                except Exception as e:  # noqa: BLE001
                    self._log(f"Error during timeout cleanup: {e}", "error")

            self._session_timer = threading.Timer(self.config.session_timeout, timeout_handler)
            self._session_timer.daemon = True
            self._session_timer.start()

    def _stop_session_timer(self) -> None:
        """Stop session timeout timer."""
        if self._session_timer:
            self._session_timer.cancel()
            self._session_timer = None

    def _add_restricted_module_patterns(self) -> None:
        """Derive import patterns for the policy's restricted modules.

        Works on a private deep copy of the caller's pristine policy so repeated
        checks neither accumulate duplicate patterns nor mutate the object the
        caller passed in.
        """
        if not self.config.security_policy or not self.config.security_policy.restricted_modules:
            return

        if self._base_security_policy is None:
            self._base_security_policy = self.config.security_policy.model_copy(deep=True)

        policy = self._base_security_policy.model_copy(deep=True)
        for module in policy.restricted_modules or []:
            policy.add_pattern(
                SecurityPattern(
                    pattern=self.language_handler.get_import_patterns(module.name),
                    description=module.description,
                    severity=module.severity,
                )
            )
        self.config.security_policy = policy

    def _check_pattern_violations(self, filtered_code: str) -> tuple[bool, list[SecurityPattern]]:
        """Check for pattern violations in the filtered code.

        Args:
            filtered_code (str): Code with comments filtered out.

        Returns:
            tuple[bool, list[SecurityPattern]]: A tuple containing safety status and violations.

        """
        violations: list[SecurityPattern] = []

        if not self.config.security_policy or not self.config.security_policy.patterns:
            return True, []

        for pattern_obj in self.config.security_policy.patterns:
            if not pattern_obj.pattern:
                continue

            violation_found = self._check_single_pattern(pattern_obj, filtered_code)
            if violation_found:
                violations.append(pattern_obj)

                # Check if this violation should cause immediate failure
                if self._should_fail_on_violation(pattern_obj):
                    return False, violations

        return True, violations

    def _check_single_pattern(self, pattern_obj: SecurityPattern, filtered_code: str) -> bool:
        """Check a single security pattern against the code.

        Args:
            pattern_obj (SecurityPattern): The pattern to check.
            filtered_code (str): Code with comments filtered out.

        Returns:
            bool: True if pattern matches (violation found), False otherwise.

        """
        try:
            return bool(re.search(pattern_obj.pattern, filtered_code))
        except re.error as e:
            self._log(f"Invalid regex pattern '{pattern_obj.pattern}': {e}", "error")
            return False

    def _should_fail_on_violation(self, pattern_obj: SecurityPattern) -> bool:
        """Determine if a security violation should cause immediate failure.

        Args:
            pattern_obj (SecurityPattern): The pattern that was violated.

        Returns:
            bool: True if execution should fail immediately, False otherwise.

        """
        if not self.config.security_policy or not self.config.security_policy.severity_threshold:
            return False

        return (
            self.config.security_policy.severity_threshold > SecurityIssueSeverity.SAFE
            and pattern_obj.severity >= self.config.security_policy.severity_threshold
        )

    def _check_security_policy(self, code: str) -> tuple[bool, list[SecurityPattern]]:
        r"""Check code against security policy.

        Args:
            code (str): The code to check.

        Returns:
            tuple[bool, list[SecurityPattern]]: A tuple containing a boolean indicating if the code is safe
                                                and a list of security patterns that were violated.

        """
        if not self.config.security_policy:
            return True, []

        if not self.language_handler:
            raise LanguageHandlerNotInitializedError(self.config.lang)

        # Add patterns for restricted modules
        self._add_restricted_module_patterns()

        # If no patterns are configured, code is safe
        if not self.config.security_policy.patterns:
            return True, []

        # Check for pattern violations
        filtered_code = self.language_handler.filter_comments(code)
        return self._check_pattern_violations(filtered_code)

    def is_safe(self, code: str) -> tuple[bool, list[SecurityPattern]]:
        r"""Check if code is safe to execute.

        Args:
            code (str): The code to check.

        Returns:
            tuple[bool, list[SecurityPattern]]: A tuple containing a boolean indicating if the code is safe
                                                and a list of security patterns that were violated.

        """
        return self._check_security_policy(code)

    def _enforce_security_policy(self, code: str) -> None:
        """Run the security policy and raise if violations are present.

        This helper is invoked by ``run(..., enforce_security_policy=True)`` and
        by ``safe_run`` *before* any container interaction so policy-blocked
        code never pays the container-spinup cost. It reuses ``is_safe`` so the
        scanning logic stays in a single place.

        Raises:
            SecurityPolicyViolation: If a security policy is configured and the
                code matches any pattern (or restricted-module import) at or
                above the configured severity threshold.

        """
        if not self.config.security_policy:
            return

        is_safe, violations = self.is_safe(code)
        if not is_safe:
            threshold = self.config.security_policy.severity_threshold
            raise SecurityPolicyViolation(violations=violations, severity_threshold=threshold)

    def install(self, libraries: list[str] | None = None) -> None:
        r"""Install libraries into the sandbox environment.

        This method uses the language-specific handler to determine the correct installation
        commands for the given libraries. It then executes these commands within the sandbox.

        Args:
            libraries (list[str] | None, optional): A list of library names to install.
                                                    If None or empty, no installation is performed.
                                                    Defaults to None.

        Raises:
            LibraryInstallationNotSupportedError: If the active language handler does not support
                                                on-the-fly library installation.
            CommandFailedError: If any library installation command fails.

        """
        if not libraries:
            return

        if self.config.skip_environment_setup:
            # Log detailed guidance for users
            self._log("Library installation is not supported when skip_environment_setup is True", "error")
            self._log(
                "Consider either using a pre-configured image or installing libraries using `execute_command` method",
                "info",
            )
            self._log("To enable library installation, set skip_environment_setup to False", "info")

            raise LibraryInstallationNotSupportedError(self.config.lang)

        if not self.language_handler.is_support_library_installation:
            raise LibraryInstallationNotSupportedError(self.config.lang)

        if self.config.security_policy and self.config.security_policy.restricted_modules:
            for library in libraries:
                if any(library == module.name for module in self.config.security_policy.restricted_modules):
                    msg = f"Library {library} is not allowed to be installed"
                    raise SecurityViolationError(msg)

        # Create runtime context for language handler
        runtime_context = RuntimeContext(
            workdir=self.config.workdir,
            python_executable_path=(self.python_executable_path if self.language_handler.name == "python" else None),
            pip_executable_path=(self.pip_executable_path if self.language_handler.name == "python" else None),
            pip_cache_dir=(self.pip_cache_dir_path if self.language_handler.name == "python" else None),
        )

        library_installation_commands: list[str | tuple[str, str | None]] = [
            (
                self.language_handler.get_library_installation_command(library, runtime_context=runtime_context),
                self.config.workdir,
            )
            for library in libraries
        ]
        if self.language_handler.name == SupportedLanguage.CPP:
            library_installation_commands.insert(0, (self._apt_preparation_command(), self.config.workdir))
        output = self.execute_commands(library_installation_commands)
        if output.exit_code:
            msg = f"install {' '.join(libraries)}"
            raise CommandFailedError(msg, output.exit_code, output.stderr or output.stdout)

    def _apt_preparation_command(self) -> str:
        """Return a command that creates apt's cache directory and fetches package lists if the image has none."""
        cache_dir = shlex.quote(f"{self.config.workdir}/apt-cache/archives/partial")
        has_lists = f"ls {APT_LISTS_DIR}/*_Packages* >/dev/null 2>&1"
        # apt-get update exits with 0 even if every download failed, so check for the lists again.
        script = f"mkdir -p {cache_dir} && {{ {has_lists} || {{ apt-get update && {has_lists}; }}; }}"
        return f"sh -c {shlex.quote(script)}"

    def execute_commands(
        self,
        commands: list[str | tuple[str, str | None]],
        workdir: str | None = None,
        on_stdout: StreamCallback | None = None,
        on_stderr: StreamCallback | None = None,
    ) -> ConsoleOutput:
        r"""Execute a sequence of commands within the sandbox container.

        This method executes the commands in order and returns the
        ConsoleOutput of the first command that fails or, if all succeed,
        the output of the last command.

        Args:
            commands (list[str | tuple[str, str | None]]): A list of commands to execute.
                Each item can be either:
                - A string: The command will be run in the `workdir` specified for this method call.
                - A tuple (command_string, specific_workdir): The command will be run in the
                    `specific_workdir`. If `specific_workdir` is None, the container's default may be used.
            workdir (str | None, optional): The default working directory to use for commands
                                        that do not specify their own. Defaults to None.
            on_stdout (StreamCallback | None): Optional callback invoked with each decoded stdout chunk.
            on_stderr (StreamCallback | None): Optional callback invoked with each decoded stderr chunk.

        Returns:
            ConsoleOutput: The output of the last successfully executed command.

        """
        output = ConsoleOutput(exit_code=0)

        for command in commands:
            if isinstance(command, tuple) or (
                isinstance(command, list)
                and len(command) == 2  # noqa: PLR2004
                and isinstance(command[0], str)
                and (isinstance(command[1], str) or command[1] is None)
            ):
                cmd_str, cmd_workdir = command
                output = self.execute_command(cmd_str, workdir=cmd_workdir, on_stdout=on_stdout, on_stderr=on_stderr)
            else:
                output = self.execute_command(command, workdir=workdir, on_stdout=on_stdout, on_stderr=on_stderr)

            if output.exit_code:
                return output

        return output

    @property
    def python_executable_path(self) -> str:
        """Return path to the session's Python executable inside the sandbox."""
        return f"{self._python_env_dir}/bin/python"

    @property
    def pip_executable_path(self) -> str:
        """Return path to the session's pip executable inside the sandbox."""
        return f"{self._python_env_dir}/bin/pip"

    @property
    def pip_cache_dir_path(self) -> str:
        """Return path to the pip cache directory inside the sandbox."""
        return self._python_pip_cache_dir

    def environment_setup(self) -> None:
        r"""Set up the language-specific environment within the sandbox.

        This method is called during session initialization to prepare the environment
        for the selected programming language. This may include creating virtual environments,
        initializing package managers, setting up cache directories, etc.

        For Python, it creates a venv and pip cache directory, links libraries preinstalled in the
        image's /tmp/venv, then upgrades pip.
        For Go, it initializes a Go module.
        We will support other languages in the future.

        Note: This method is skipped when using an existing container (container_id is provided)
        or when skip_environment_setup is True.

        Raises:
            CommandFailedError: If any setup command fails.

        """
        # Skip environment setup when using existing container
        if self.using_existing_container:
            self._log("Skipping environment setup for existing container", "info")
            # Note: Libraries cannot be automatically installed in existing containers
            # User must ensure libraries are already installed or install them manually
            if self._initial_libraries:
                self._log(
                    f"Warning: Libraries {self._initial_libraries} were requested but cannot be installed "
                    "in an existing container. Libraries must be pre-installed or installed manually.",
                    "warning",
                )
            return

        # Skip environment setup if explicitly requested
        if self.config.skip_environment_setup:
            self._log("Skipping environment setup (skip_environment_setup=True)", "info")
            # Note: Libraries cannot be installed when skip_environment_setup is True
            # as library installation requires environment setup (venv, pip, etc.)
            if self._initial_libraries:
                self._log(
                    f"Warning: Libraries {self._initial_libraries} were requested but cannot be installed "
                    "because skip_environment_setup=True. Libraries must be pre-installed in the container image.",
                    "warning",
                )
            return

        self.execute_commands([
            (f"mkdir -p {self.config.workdir}", None),
        ])

        match self.language_handler.name:
            case SupportedLanguage.PYTHON:
                venv_dir = self._python_env_dir
                pip_cache_dir = self._python_pip_cache_dir
                pip_bin = self.pip_executable_path
                # Create venv and cache directory first
                self.execute_commands([
                    (f"python -m venv --system-site-packages {venv_dir}", None),
                    (f"mkdir -p {pip_cache_dir}", None),
                ])

                self._ensure_ownership([venv_dir, pip_cache_dir])
                self._link_image_python_libraries()

                # Now upgrade pip with proper ownership and cache
                self.execute_commands([
                    (
                        f"{pip_bin} install --upgrade pip --cache-dir {pip_cache_dir}",
                        None,
                    ),
                ])
            case SupportedLanguage.GO:
                self.execute_commands([
                    (GO_CREATE_MODULE_COMMAND, self.config.workdir),
                    (GO_TIDY_MODULE_COMMAND, self.config.workdir),
                ])

        # Install libraries if provided during initialization (e.g., from pool manager)
        # This happens after environment setup is complete
        if self._initial_libraries:
            self._log(f"Installing pre-configured libraries: {self._initial_libraries}", "info")
            self.install(self._initial_libraries)

    def _link_image_python_libraries(self) -> None:
        """Make libraries preinstalled in the image's virtual environment importable in the session's one."""
        code = shlex.quote(PYTHON_LINK_IMAGE_VENV_CODE)
        output = self.execute_commands([
            (f"{self.python_executable_path} -c {code} {shlex.quote(PYTHON_VENV_DIR)}", None),
        ])
        if output.exit_code:
            self._log(f"Could not link the image's Python libraries: {output.stderr or output.stdout}", "warning")

    def run(
        self,
        code: str,
        libraries: list | None = None,
        timeout: float | None = None,
        on_stdout: StreamCallback | None = None,
        on_stderr: StreamCallback | None = None,
        enforce_security_policy: bool = False,
    ) -> ConsoleOutput:
        r"""Run the provided code within the sandbox session.

        This method performs the following steps:
        1. Ensures the session is open (container is running).
        2. Installs any specified `libraries` using the language-specific handler.
        3. Writes the `code` to a temporary file on the host.
        4. Copies this temporary file into the container at the configured `workdir`.
        5. Retrieves execution commands from the language handler.
        6. Executes these commands in the container using `execute_commands`.

        Args:
            code (str): The code string to execute.
            libraries (list | None, optional): A list of libraries to install before running the code.
                                            Defaults to None.
            timeout (float | None, optional): The timeout for the execution of the code.
                Defaults to None.
            on_stdout (StreamCallback | None): Optional callback invoked with each decoded stdout
                chunk as it arrives during execution. When provided, streaming mode is automatically
                enabled even if the session was created with ``stream=False``. The full accumulated
                stdout is still returned in the ``ConsoleOutput``. Note: callbacks execute in a
                worker thread; ensure your callback is thread-safe.
            on_stderr (StreamCallback | None): Optional callback invoked with each decoded stderr
                chunk as it arrives during execution. Same threading note as ``on_stdout``.
            enforce_security_policy (bool, optional): When ``True``, the configured
                ``SecurityPolicy`` is enforced *before* any container interaction. If the
                code matches any pattern (or restricted-module import) at or above the
                configured severity threshold, a ``SecurityPolicyViolation`` is raised and
                the code is never executed. Defaults to ``False`` for backwards
                compatibility — callers wanting first-class enforcement should set this to
                ``True`` (or use the ``safe_run`` wrapper).

        Returns:
            ConsoleOutput: An object containing the stdout, stderr, and exit code from the code execution.

        Raises:
            NotOpenSessionError: If the session (container) is not currently open/running.
            CommandFailedError: If any of the execution commands fail.
            SecurityPolicyViolation: If ``enforce_security_policy=True`` and the code
                violates the configured security policy.

        """
        if enforce_security_policy:
            self._enforce_security_policy(code)

        if not self.container or not self.is_open:
            raise NotOpenSessionError

        self._check_session_timeout()
        actual_timeout = timeout or self.config.get_execution_timeout()

        def _run_code() -> ConsoleOutput:
            self.install(libraries)
            temp_file_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,  # Set delete=False so we can access it after the 'with' block
                    dir=Path(tempfile.gettempdir()).resolve(),  # Canonicalize trusted host temp ancestors.
                    suffix=f".{self.language_handler.file_extension}",
                    mode="w",  # Open in text mode for writing strings directly
                    encoding="utf-8",
                ) as code_file:
                    code_file.write(code)
                    temp_file_path = code_file.name

                code_dest_file = (
                    Path(self.config.workdir) / f"{uuid.uuid4().hex}.{self.language_handler.file_extension}"
                )
                code_dest_path_posix = code_dest_file.as_posix()
                self.copy_to_runtime(temp_file_path, code_dest_path_posix)

                # Create runtime context for execution
                # Use venv paths for Python when:
                # 1. Not skipping environment setup (normal case)
                # 2. OR when skip_environment_setup=True but using existing container
                #    (pooled containers have venv)
                #    Note: For pooled containers, skip_environment_setup=True means
                #    "don't set up again", but the venv already exists from pool
                #    initialization, so we should use it.
                use_venv_paths = self.language_handler.name == "python" and (
                    not self.config.skip_environment_setup or self.using_existing_container
                )
                runtime_context = RuntimeContext(
                    workdir=self.config.workdir,
                    python_executable_path=(self.python_executable_path if use_venv_paths else None),
                    pip_executable_path=(self.pip_executable_path if use_venv_paths else None),
                    pip_cache_dir=(self.pip_cache_dir_path if use_venv_paths else None),
                )

                commands = self.language_handler.get_execution_commands(
                    code_dest_path_posix, runtime_context=runtime_context
                )
                return self.execute_commands(
                    cast("list[str | tuple[str, str | None]]", commands),
                    workdir=self.config.workdir,
                    on_stdout=on_stdout,
                    on_stderr=on_stderr,
                )
            finally:
                # Clean up the temporary file if it was created
                if temp_file_path:
                    Path(temp_file_path).unlink(missing_ok=True)

        try:
            result = self._execute_with_timeout(_run_code, timeout=actual_timeout)
            return cast("ConsoleOutput", result)
        except SandboxTimeoutError:
            self._handle_timeout()
            raise

    def safe_run(self, code: str, **kwargs: Any) -> ConsoleOutput:
        r"""Run ``code`` with the configured security policy enforced (see :meth:`run`)."""
        return self.run(code, enforce_security_policy=True, **kwargs)

    @abstractmethod
    def _handle_timeout(self) -> None:
        r"""Handle timeout cleanup - backend specific.

        Must be implemented by subclasses.
        """
        raise NotImplementedError

    @abstractmethod
    def _connect_to_existing_container(self, container_id: str) -> None:
        r"""Connect to an existing container - backend specific.

        Must be implemented by subclasses.

        Args:
            container_id (str): The ID of the existing container to connect to.

        """
        raise NotImplementedError

    @abstractmethod
    def open(self) -> None:
        r"""Open session.

        Must be implemented by subclasses.
        """
        self._start_session_timer()
        self.is_open = True

    @abstractmethod
    def close(self) -> None:
        r"""Close session.

        Must be implemented by subclasses.
        """
        self._stop_session_timer()
        self.is_open = False

    def __enter__(self) -> "BaseSession":
        r"""Enter the runtime context for the session (invokes `open()`).

        This allows the session to be used with the `with` statement, ensuring
        that `open()` is called at the beginning of the block and `close()` is called
        at the end, even if errors occur. If `open()` fails, the session is closed
        before the error is raised, because `__exit__` does not run in that case.

        Returns:
            Session: The current session instance.

        """
        try:
            self.open()
        except BaseException:
            self._close_after_failed_open()
            raise
        return self

    def _close_after_failed_open(self) -> None:
        r"""Release what `open()` created before it failed.

        An error during the cleanup is only logged, so that the caller gets the error of `open()`.
        """
        try:
            self.close()
        except Exception:
            self.logger.exception("Failed to close the session after an error in open()")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        r"""Exit the runtime context for the session (invokes `close()`).

        Ensures that the session's `close()` method is called when the `with` block is exited,
        regardless of whether an exception occurred within the block.

        Args:
            exc_type (type[BaseException] | None): The type of the exception that caused the
                                                    context to be exited, if any.
            exc_val (BaseException | None): The exception instance that caused the context
                                            to be exited, if any.
            exc_tb (types.TracebackType | None): A traceback object associated with the
                                                exception, if any.

        """
        self.close()
