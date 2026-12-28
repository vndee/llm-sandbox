# ruff: noqa: E501, SLF001, ARG002, PLR2004, FBT003
"""Test cases for the new architecture BaseSession."""

import logging
import shlex
import subprocess
import sys
import venv
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock, call, patch

import pytest

from llm_sandbox.const import SupportedLanguage
from llm_sandbox.core.config import SessionConfig
from llm_sandbox.core.mixins import ContainerAPI
from llm_sandbox.core.session_base import BaseSession
from llm_sandbox.data import ConsoleOutput
from llm_sandbox.exceptions import (
    CommandFailedError,
    LanguageHandlerNotInitializedError,
    LibraryInstallationNotSupportedError,
    NotOpenSessionError,
    SandboxTimeoutError,
    SecurityViolationError,
)
from llm_sandbox.language_handlers.factory import LanguageHandlerFactory
from llm_sandbox.language_handlers.runtime_context import RuntimeContext
from llm_sandbox.security import RestrictedModule, SecurityIssueSeverity, SecurityPattern, SecurityPolicy


class MockLanguageHandler:
    """Mock language handler for testing."""

    def __init__(self, name: str = "python", file_extension: str = "py", supports_installation: bool = True) -> None:
        """Initialize mock language handler."""
        self.name = name
        self.file_extension = file_extension
        self._supports_installation = supports_installation

    @property
    def is_support_library_installation(self) -> bool:
        """Check if library installation is supported."""
        return self._supports_installation

    def get_library_installation_command(self, library: str, runtime_context: RuntimeContext | None = None) -> str:
        """Get library installation command."""
        return f"pip install {library}"

    def get_execution_commands(self, filename: str, runtime_context: RuntimeContext | None = None) -> list[str]:
        """Get execution commands.

        If a runtime_context with a python_executable_path is provided, use that
        executable. This mirrors the behaviour of the real PythonHandler and
        allows tests to detect when a virtualenv python path is (incorrectly)
        injected while skip_environment_setup=True.
        """
        if runtime_context and runtime_context.python_executable_path:
            return [f"{runtime_context.python_executable_path} {filename}"]

        # Fall back to system Python for backwards compatibility
        return [f"python {filename}"]

    def filter_comments(self, code: str) -> str:
        """Filter comments."""
        return code

    def get_import_patterns(self, module_name: str) -> str:
        """Get import patterns."""
        return f"import {module_name}"


class MockBaseSession(BaseSession):
    """Concrete implementation of BaseSession for testing."""

    def __init__(self, config: SessionConfig, **kwargs: Any) -> None:
        """Initialize mock base session."""
        super().__init__(config, **kwargs)
        self.container_api = Mock(spec=ContainerAPI)

    def _handle_timeout(self) -> None:
        """Mock implementation of timeout handler."""

    def open(self) -> None:
        """Mock implementation of open."""
        super().open()

    def close(self) -> None:
        """Mock implementation of close."""
        super().close()

    def _ensure_directory_exists(self, path: str) -> None:
        """Mock implementation."""

    def _ensure_ownership(self, paths: list[str]) -> None:
        """Mock implementation."""

    def _process_non_stream_output(self, output: str) -> tuple[str, str]:
        """Mock implementation."""
        return "stdout", "stderr"

    def _process_stream_output(self, output: str) -> tuple[str, str]:
        """Mock implementation."""
        return "stream_stdout", "stream_stderr"

    def _connect_to_existing_container(self, pod_id: str) -> None:
        """Mock implementation."""


class TestBaseSessionInit:
    """Test BaseSession initialization."""

    @patch.object(LanguageHandlerFactory, "create_handler")
    def test_init_basic(self, mock_create_handler: MagicMock) -> None:
        """Test basic initialization."""
        mock_handler = MockLanguageHandler()
        mock_create_handler.return_value = mock_handler

        config = SessionConfig(lang=SupportedLanguage.PYTHON)
        session = MockBaseSession(config)

        assert session.config == config
        assert session.verbose == config.verbose
        assert session.language_handler == mock_handler
        assert session.container is None
        assert session.is_open is False
        assert session._session_start_time is None
        assert session._session_timer is None

    @patch.object(LanguageHandlerFactory, "create_handler")
    def test_init_with_verbose(self, mock_create_handler: MagicMock) -> None:
        """Test initialization with verbose logging."""
        mock_handler = MockLanguageHandler()
        mock_create_handler.return_value = mock_handler

        config = SessionConfig(lang=SupportedLanguage.PYTHON, verbose=True)
        session = MockBaseSession(config)

        assert session.verbose is True

    @patch.object(LanguageHandlerFactory, "create_handler")
    def test_init_creates_logger(self, mock_create_handler: MagicMock) -> None:
        """Test that logger is created properly."""
        mock_handler = MockLanguageHandler()
        mock_create_handler.return_value = mock_handler

        config = SessionConfig(lang=SupportedLanguage.PYTHON)
        session = MockBaseSession(config)

        assert isinstance(session.logger, logging.Logger)


class TestBaseSessionLogging:
    """Test BaseSession logging functionality."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler()
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON, verbose=True)
            self.session = MockBaseSession(config)
            self.session.logger = Mock()

    def test_log_verbose_enabled(self) -> None:
        """Test logging when verbose is enabled."""
        self.session._log("test message", "info")
        self.session.logger.info.assert_called_once_with("test message")

    def test_log_verbose_disabled(self) -> None:
        """Test logging when verbose is disabled."""
        self.session.verbose = False
        self.session._log("test message", "info")
        self.session.logger.info.assert_not_called()

    def test_log_different_levels(self) -> None:
        """Test logging with different levels."""
        self.session._log("warning message", "warning")
        self.session.logger.warning.assert_called_once_with("warning message")

        self.session._log("error message", "error")
        self.session.logger.error.assert_called_once_with("error message")


class TestBaseSessionTimeout:
    """Test session timeout functionality."""

    def test_session_timeout_with_cleanup_error(self) -> None:
        """Test session timeout when cleanup fails."""
        config = SessionConfig(session_timeout=0.1)  # Very short timeout
        session = MockBaseSession(config)

        # Mock close method to raise an exception
        with (
            patch.object(session, "close", side_effect=Exception("Cleanup failed")),
            patch.object(session, "_log") as mock_log,
            patch("threading.Timer") as mock_timer,
        ):
            # Create a mock timer instance that will call the timeout handler immediately
            mock_timer_instance = Mock()
            mock_timer.return_value = mock_timer_instance

            session._start_session_timer()

            # Get the timeout handler that was passed to Timer
            timeout_handler = mock_timer.call_args[0][1]

            # Call the timeout handler directly to simulate timeout
            timeout_handler()

            # Should log the cleanup error
            mock_log.assert_any_call("Error during timeout cleanup: Cleanup failed", "error")

    def test_session_timeout_handler_logs_timeout(self) -> None:
        """Test that session timeout handler logs timeout message."""
        config = SessionConfig(session_timeout=0.1)  # Very short timeout
        session = MockBaseSession(config)

        with (
            patch.object(session, "close"),
            patch.object(session, "_log") as mock_log,
            patch("threading.Timer") as mock_timer,
        ):
            # Create a mock timer instance that will call the timeout handler immediately
            mock_timer_instance = Mock()
            mock_timer.return_value = mock_timer_instance

            session._start_session_timer()

            # Get the timeout handler that was passed to Timer
            timeout_handler = mock_timer.call_args[0][1]

            # Call the timeout handler directly to simulate timeout
            timeout_handler()

            # Should log timeout message
            mock_log.assert_any_call("Session timed out after 0.1 seconds", "warning")


class TestBaseSessionSecurity:
    """Test BaseSession security functionality."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler()
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON)
            self.session = MockBaseSession(config)

    def test_check_security_policy_no_policy(self) -> None:
        """Test security check when no policy is set."""
        self.session.config.security_policy = None

        is_safe, violations = self.session._check_security_policy("print('hello')")

        assert is_safe is True
        assert violations == []

    def test_check_security_policy_no_language_handler(self) -> None:
        """Test security check when no language handler is initialized."""
        self.session.language_handler = None  # type: ignore[assignment]
        self.session.config.security_policy = SecurityPolicy()

        with pytest.raises(LanguageHandlerNotInitializedError):
            self.session._check_security_policy("print('hello')")

    def test_check_security_policy_with_restricted_modules(self) -> None:
        """Test security check with restricted modules."""
        restricted_module = RestrictedModule(
            name="os", description="Operating system interface", severity=SecurityIssueSeverity.HIGH
        )

        policy = SecurityPolicy(restricted_modules=[restricted_module], severity_threshold=SecurityIssueSeverity.MEDIUM)
        self.session.config.security_policy = policy

        # Mock the language handler's get_import_patterns method
        with patch.object(self.session.language_handler, "get_import_patterns", return_value="import os"):
            is_safe, violations = self.session._check_security_policy("import os")

            assert is_safe is False
            assert len(violations) == 1
            assert violations[0].severity == SecurityIssueSeverity.HIGH

    def test_check_security_policy_with_patterns(self) -> None:
        """Test security check with custom patterns."""
        pattern = SecurityPattern(
            pattern="eval\\(", description="Dangerous eval function", severity=SecurityIssueSeverity.HIGH
        )

        policy = SecurityPolicy(patterns=[pattern], severity_threshold=SecurityIssueSeverity.MEDIUM)
        self.session.config.security_policy = policy

        is_safe, violations = self.session._check_security_policy("eval('malicious code')")

        assert is_safe is False
        assert len(violations) == 1

    def test_is_safe_wrapper(self) -> None:
        """Test the is_safe method wrapper."""
        self.session.config.security_policy = None

        is_safe, violations = self.session.is_safe("print('hello')")

        assert is_safe is True
        assert violations == []


class TestBaseSessionLibraryInstallation:
    """Test BaseSession library installation functionality."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler()
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON)
            self.session = MockBaseSession(config)

    @patch.object(MockBaseSession, "execute_commands")
    def test_install_no_libraries(self, mock_execute_commands: Mock) -> None:
        """Test install method with no libraries."""
        mock_execute_commands.return_value = ConsoleOutput(exit_code=0)

        self.session.install(None)
        mock_execute_commands.assert_not_called()

        self.session.install([])
        mock_execute_commands.assert_not_called()

    def test_install_language_not_supported(self) -> None:
        """Test install when language doesn't support installation."""
        # Create a handler that doesn't support installation
        with (
            patch.object(self.session.language_handler, "_supports_installation", False),
            pytest.raises(LibraryInstallationNotSupportedError),
        ):
            self.session.install(["numpy"])

    def test_install_restricted_library(self) -> None:
        """Test install with security policy blocking libraries."""
        restricted_module = RestrictedModule(
            name="os", description="Operating system interface", severity=SecurityIssueSeverity.HIGH
        )

        policy = SecurityPolicy(restricted_modules=[restricted_module])
        self.session.config.security_policy = policy

        with pytest.raises(SecurityViolationError):
            self.session.install(["os"])

    @patch.object(MockBaseSession, "execute_commands")
    def test_install_success(self, mock_execute_commands: Mock) -> None:
        """Test successful library installation."""
        mock_execute_commands.return_value = ConsoleOutput(exit_code=0)

        self.session.install(["numpy", "pandas"])

        expected_commands = [
            ("pip install numpy", self.session.config.workdir),
            ("pip install pandas", self.session.config.workdir),
        ]
        mock_execute_commands.assert_called_once_with(expected_commands)

    def test_install_reports_a_failed_command(self) -> None:
        """Test that install raises the output of the package manager when it fails."""
        with (
            patch.object(
                self.session,
                "execute_command",
                side_effect=[
                    ConsoleOutput(exit_code=0),
                    ConsoleOutput(exit_code=1, stderr="ERROR: No matching distribution found for pandsa"),
                ],
            ),
            pytest.raises(CommandFailedError, match="No matching distribution found for pandsa"),
        ):
            self.session.install(["numpy", "pandsa", "requests"])


class TestBaseSessionCommandExecution:
    """Test BaseSession command execution functionality."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler()
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON)
            self.session = MockBaseSession(config)

    @patch.object(MockBaseSession, "execute_command")
    def test_execute_commands_string_commands(self, mock_execute_command: Mock) -> None:
        """Test execute_commands with string commands."""
        mock_execute_command.side_effect = [
            ConsoleOutput(exit_code=0, stdout="output1"),
            ConsoleOutput(exit_code=0, stdout="output2"),
        ]

        result = self.session.execute_commands(["ls", "pwd"], workdir="/test")

        assert result.stdout == "output2"  # Last command's output
        expected_call_count = 2
        assert mock_execute_command.call_count == expected_call_count
        mock_execute_command.assert_has_calls([
            call("ls", workdir="/test", on_stdout=None, on_stderr=None),
            call("pwd", workdir="/test", on_stdout=None, on_stderr=None),
        ])

    @patch.object(MockBaseSession, "execute_command")
    def test_execute_commands_tuple_commands(self, mock_execute_command: Mock) -> None:
        """Test execute_commands with tuple commands."""
        mock_execute_command.side_effect = [
            ConsoleOutput(exit_code=0, stdout="output1"),
            ConsoleOutput(exit_code=0, stdout="output2"),
        ]

        commands: list[str | tuple[str, str | None]] = [("ls", "/custom1"), ("pwd", "/custom2")]
        result = self.session.execute_commands(commands)

        assert result.stdout == "output2"
        mock_execute_command.assert_has_calls([
            call("ls", workdir="/custom1", on_stdout=None, on_stderr=None),
            call("pwd", workdir="/custom2", on_stdout=None, on_stderr=None),
        ])

    @patch.object(MockBaseSession, "execute_command")
    def test_execute_commands_mixed_commands(self, mock_execute_command: Mock) -> None:
        """Test execute_commands with mixed command types."""
        mock_execute_command.side_effect = [
            ConsoleOutput(exit_code=0, stdout="output1"),
            ConsoleOutput(exit_code=0, stdout="output2"),
        ]

        commands: list[str | tuple[str, str | None]] = ["ls", ("pwd", "/custom")]
        result = self.session.execute_commands(commands, workdir="/default")

        assert result.stdout == "output2"
        mock_execute_command.assert_has_calls([
            call("ls", workdir="/default", on_stdout=None, on_stderr=None),
            call("pwd", workdir="/custom", on_stdout=None, on_stderr=None),
        ])

    @patch.object(MockBaseSession, "execute_command")
    def test_execute_commands_command_failure(self, mock_execute_command: Mock) -> None:
        """Test execute_commands when a command fails."""
        mock_execute_command.side_effect = [
            ConsoleOutput(exit_code=0, stdout="success"),
            ConsoleOutput(exit_code=1, stdout="", stderr="error"),
        ]

        result = self.session.execute_commands(["ls", "invalid_command"])
        assert result.exit_code == 1


class TestBaseSessionEnvironmentSetup:
    """Test BaseSession environment setup functionality."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler(name=SupportedLanguage.PYTHON)
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON, workdir="/sandbox")
            self.session = MockBaseSession(config)

    @patch.object(MockBaseSession, "execute_commands")
    def test_environment_setup_python(self, mock_execute_commands: Mock) -> None:
        """Test environment setup for Python."""
        self.session.environment_setup()

        # Should be called multiple times for Python setup
        min_expected_calls = 2
        assert mock_execute_commands.call_count >= min_expected_calls

    @patch.object(MockBaseSession, "execute_commands")
    def test_environment_setup_go(self, mock_execute_commands: Mock) -> None:
        """Test environment setup for Go."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler(name=SupportedLanguage.GO)
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.GO, workdir="/sandbox")
            session = MockBaseSession(config)

            session.environment_setup()

            # Should be called for Go setup
            assert mock_execute_commands.call_count >= 1

    @patch.object(MockBaseSession, "install")
    @patch.object(MockBaseSession, "execute_commands")
    def test_environment_setup_installs_initial_libraries(
        self, mock_execute_commands: Mock, mock_install: Mock
    ) -> None:
        """Test that libraries passed during initialization are installed during environment_setup."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler(name=SupportedLanguage.PYTHON)
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON, workdir="/sandbox")
            # Pass libraries during initialization (as would happen from pool manager)
            session = MockBaseSession(config, libraries=["numpy", "pandas"])

            # Verify libraries are stored
            assert session._initial_libraries == ["numpy", "pandas"]

            # Call environment_setup
            session.environment_setup()

            # Verify install was called with the libraries
            mock_install.assert_called_once_with(["numpy", "pandas"])

    @patch.object(MockBaseSession, "install")
    @patch.object(MockBaseSession, "execute_commands")
    def test_environment_setup_no_libraries_when_none_provided(
        self, mock_execute_commands: Mock, mock_install: Mock
    ) -> None:
        """Test that install is not called when no libraries are provided."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler(name=SupportedLanguage.PYTHON)
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON, workdir="/sandbox")
            session = MockBaseSession(config)  # No libraries parameter

            # Verify no libraries stored
            assert session._initial_libraries is None

            # Call environment_setup
            session.environment_setup()

            # Verify install was not called
            mock_install.assert_not_called()

    @patch.object(MockBaseSession, "install")
    @patch.object(MockBaseSession, "execute_commands")
    def test_environment_setup_skips_libraries_when_skip_setup_true(
        self, mock_execute_commands: Mock, mock_install: Mock
    ) -> None:
        """Test that libraries are not installed when skip_environment_setup is True."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler(name=SupportedLanguage.PYTHON)
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON, workdir="/sandbox", skip_environment_setup=True)
            session = MockBaseSession(config, libraries=["numpy"])

            # Call environment_setup
            session.environment_setup()

            # Verify install was not called (environment setup was skipped)
            mock_install.assert_not_called()


class TestBaseSessionSkipEnvironmentSetup:
    """Test BaseSession skip_environment_setup functionality."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler(name=SupportedLanguage.PYTHON)
            mock_create_handler.return_value = mock_handler

            self.mock_create_handler = mock_create_handler

    @patch.object(MockBaseSession, "execute_commands")
    @patch.object(MockBaseSession, "_ensure_ownership")
    def test_skip_environment_setup_true(self, mock_ownership: Mock, mock_execute_commands: Mock) -> None:
        """Test that environment setup is skipped when skip_environment_setup=True."""
        config = SessionConfig(lang=SupportedLanguage.PYTHON, workdir="/sandbox", skip_environment_setup=True)
        session = MockBaseSession(config)

        session.environment_setup()

        # Should NOT call execute_commands when skipping setup
        mock_execute_commands.assert_not_called()
        mock_ownership.assert_not_called()

    @patch.object(MockBaseSession, "execute_commands")
    @patch.object(MockBaseSession, "_ensure_ownership")
    def test_skip_environment_setup_false(self, mock_ownership: Mock, mock_execute_commands: Mock) -> None:
        """Test that environment setup runs normally when skip_environment_setup=False."""
        config = SessionConfig(lang=SupportedLanguage.PYTHON, workdir="/sandbox", skip_environment_setup=False)
        session = MockBaseSession(config)

        session.environment_setup()

        # Should call execute_commands when NOT skipping setup
        min_expected_calls = 2  # Python requires multiple setup steps
        assert mock_execute_commands.call_count >= min_expected_calls

    @patch.object(MockBaseSession, "execute_commands")
    def test_skip_environment_setup_existing_container(self, mock_execute_commands: Mock) -> None:
        """Test that environment setup is skipped for existing containers regardless of skip flag."""
        config = SessionConfig(
            lang=SupportedLanguage.PYTHON,
            workdir="/sandbox",
            container_id="existing-container",
            skip_environment_setup=False,  # Even with False, should skip for existing container
        )
        session = MockBaseSession(config)

        session.environment_setup()

        # Should NOT call execute_commands for existing containers
        mock_execute_commands.assert_not_called()

    @patch.object(MockBaseSession, "execute_commands")
    def test_skip_environment_setup_different_languages(self, mock_execute_commands: Mock) -> None:
        """Test skip_environment_setup works for different languages."""
        for lang in [SupportedLanguage.PYTHON, SupportedLanguage.GO, SupportedLanguage.JAVA]:
            with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
                mock_handler = MockLanguageHandler(name=lang)
                mock_create_handler.return_value = mock_handler

                config = SessionConfig(lang=lang, workdir="/sandbox", skip_environment_setup=True)
                session = MockBaseSession(config)

                session.environment_setup()

        # Should never call execute_commands when skipping setup
        mock_execute_commands.assert_not_called()

    def test_library_installation_blocked_when_skip_setup_true(self) -> None:
        """Test that library installation is blocked when skip_environment_setup=True."""
        config = SessionConfig(lang=SupportedLanguage.PYTHON, skip_environment_setup=True)
        session = MockBaseSession(config)

        # Mock the _log method to capture log messages
        with patch.object(session, "_log") as mock_log:
            with pytest.raises(LibraryInstallationNotSupportedError) as exc_info:
                session.install(["numpy", "pandas"])

            # Check that the exception contains the language
            error_msg = str(exc_info.value)
            assert "python" in error_msg.lower()

            # Check that detailed guidance was logged
            log_calls = [call.args for call in mock_log.call_args_list]
            log_messages = [call[0] for call in log_calls if len(call) > 0]

            assert any("skip_environment_setup is True" in msg for msg in log_messages)
            assert any("pre-configured image" in msg for msg in log_messages)
            assert any("execute_command" in msg for msg in log_messages)

    def test_library_installation_works_when_skip_setup_false(self) -> None:
        """Test that library installation works normally when skip_environment_setup=False."""
        config = SessionConfig(lang=SupportedLanguage.PYTHON, skip_environment_setup=False)
        session = MockBaseSession(config)

        # Mock execute_commands to simulate successful library installation
        with patch.object(session, "execute_commands") as mock_execute_commands:
            mock_execute_commands.return_value = ConsoleOutput(exit_code=0)

            # Should not raise an exception
            session.install(["numpy"])

            # Should call execute_commands for library installation
            mock_execute_commands.assert_called()

    def test_empty_library_list_skip_setup_true(self) -> None:
        """Test that empty library list works fine even with skip_environment_setup=True."""
        config = SessionConfig(lang=SupportedLanguage.PYTHON, skip_environment_setup=True)
        session = MockBaseSession(config)

        # Should not raise an exception for empty library list
        session.install([])
        session.install(None)

    def test_skip_environment_setup_config_default(self) -> None:
        """Test that skip_environment_setup defaults to False."""
        config = SessionConfig(lang=SupportedLanguage.PYTHON)

        assert config.skip_environment_setup is False

    def test_skip_environment_setup_config_explicit_true(self) -> None:
        """Test that skip_environment_setup can be set to True."""
        config = SessionConfig(lang=SupportedLanguage.PYTHON, skip_environment_setup=True)

        assert config.skip_environment_setup is True

    def test_skip_environment_setup_config_explicit_false(self) -> None:
        """Test that skip_environment_setup can be explicitly set to False."""
        config = SessionConfig(lang=SupportedLanguage.PYTHON, skip_environment_setup=False)

        assert config.skip_environment_setup is False

    @patch("tempfile.NamedTemporaryFile")
    @patch.object(MockBaseSession, "install")
    @patch.object(MockBaseSession, "copy_to_runtime")
    @patch.object(MockBaseSession, "execute_commands")
    def test_run_uses_system_python_when_skip_environment_setup(
        self, mock_execute_commands: Mock, mock_copy_to_runtime: Mock, mock_install: Mock, mock_tempfile: MagicMock
    ) -> None:
        """Test that run() uses system Python when skip_environment_setup=True."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler(name=SupportedLanguage.PYTHON)
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON, workdir="/sandbox", skip_environment_setup=True)
            session = MockBaseSession(config)
            session.container = Mock()
            session.is_open = True

            # Mock temporary file
            mock_file = Mock()
            mock_file.name = "/tmp/code.py"
            mock_file.write = Mock()
            mock_file.seek = Mock()
            mock_tempfile.return_value.__enter__.return_value = mock_file

            mock_execute_commands.return_value = ConsoleOutput(exit_code=0, stdout="success")

            # Call run() method
            session.run("print('hello')")

            # Verify that execute_commands was called
            mock_execute_commands.assert_called()

            # Verify that the command uses system python, not venv python
            call_args = mock_execute_commands.call_args
            commands = call_args[0][0]
            assert any("python " in cmd if isinstance(cmd, str) else "python " in cmd[0] for cmd in commands)
            assert not any(".sandbox-venv" in (cmd if isinstance(cmd, str) else cmd[0]) for cmd in commands)


@pytest.mark.skipif(sys.platform == "win32", reason="Sandbox containers use the POSIX virtual environment layout")
class TestPythonImageLibraries:
    """Libraries an image preinstalls in /tmp/venv stay importable from the session environment."""

    @staticmethod
    def _site_packages(env_dir: Path) -> Path:
        return env_dir / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "site-packages"

    @classmethod
    def _add_module(cls, env_dir: Path, name: str, value: str) -> None:
        cls._site_packages(env_dir).mkdir(parents=True, exist_ok=True)
        (cls._site_packages(env_dir) / f"{name}.py").write_text(f"VALUE = {value!r}\n")

    @staticmethod
    def _set_up(workdir: Path, image_env: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """Run environment_setup() against a real virtual environment and return its commands."""
        monkeypatch.setattr("llm_sandbox.core.session_base.PYTHON_VENV_DIR", str(image_env))
        session = MockBaseSession(SessionConfig(lang=SupportedLanguage.PYTHON, workdir=str(workdir)))
        issued: list[str] = []

        def execute(command: str, **_: Any) -> ConsoleOutput:
            issued.append(command)
            argv = shlex.split(command)
            if argv[1:3] == ["-m", "venv"]:
                venv.create(argv[-1], system_site_packages=True, with_pip=False)
            elif Path(argv[0]).name == "python":
                result = subprocess.run(argv, capture_output=True, text=True, check=False)  # noqa: S603
                return ConsoleOutput(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
            return ConsoleOutput(exit_code=0)

        with patch.object(session, "execute_command", side_effect=execute), patch.object(session, "_ensure_ownership"):
            session.environment_setup()
        return issued

    @staticmethod
    def _python(workdir: Path, code: str) -> str:
        result = subprocess.run(  # noqa: S603
            [str(workdir / ".sandbox-venv/bin/python"), "-c", code], capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    def test_image_libraries_are_importable(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A library in the image environment can be imported by session code."""
        image_env, workdir = tmp_path / "image venv", tmp_path / "work"
        self._add_module(image_env, "preinstalled_lib", "image")

        self._set_up(workdir, image_env, monkeypatch)

        assert self._python(workdir, "import preinstalled_lib; print(preinstalled_lib.VALUE)") == "image"

    def test_session_libraries_take_precedence(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A library installed by the session wins over the image's copy."""
        image_env, workdir = tmp_path / "image", tmp_path / "work"
        self._add_module(image_env, "shared_lib", "image")

        self._set_up(workdir, image_env, monkeypatch)
        self._add_module(workdir / ".sandbox-venv", "shared_lib", "session")

        assert self._python(workdir, "import shared_lib; print(shared_lib.VALUE)") == "session"

    @pytest.mark.parametrize("other_version", [False, True])
    def test_other_images_are_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other_version: bool
    ) -> None:
        """Nothing is linked without an image environment for the same Python version."""
        image_env, workdir = tmp_path / "image", tmp_path / "work"
        if other_version:
            (image_env / "lib/python2.7/site-packages").mkdir(parents=True)

        self._set_up(workdir, image_env, monkeypatch)

        assert list(self._site_packages(workdir / ".sandbox-venv").glob("*.pth")) == []
        assert str(image_env) not in self._python(workdir, "import sys; print(sys.path)")


class TestBaseSessionCodeExecution:
    """Test BaseSession code execution functionality."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler()
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON, workdir="/sandbox")
            self.session = MockBaseSession(config)
            self.session.container = Mock()
            self.session.is_open = True

    def test_run_session_not_open(self) -> None:
        """Test run method when session is not open."""
        self.session.is_open = False

        with pytest.raises(NotOpenSessionError):
            self.session.run("print('hello')")

    def test_run_no_container(self) -> None:
        """Test run method when container is None."""
        self.session.container = None

        with pytest.raises(NotOpenSessionError):
            self.session.run("print('hello')")

    @patch("tempfile.NamedTemporaryFile")
    @patch.object(MockBaseSession, "install")
    @patch.object(MockBaseSession, "copy_to_runtime")
    @patch.object(MockBaseSession, "execute_commands")
    def test_run_success(
        self, mock_execute_commands: Mock, mock_copy_to_runtime: Mock, mock_install: Mock, mock_tempfile: MagicMock
    ) -> None:
        """Test successful code execution."""
        # Mock temporary file
        mock_file = Mock()
        mock_file.name = "/tmp/code.py"
        mock_file.write = Mock()
        mock_file.seek = Mock()
        mock_tempfile.return_value.__enter__.return_value = mock_file

        mock_execute_commands.return_value = ConsoleOutput(exit_code=0, stdout="success")

        result = self.session.run("print('hello')", libraries=["numpy"])

        # Check that methods were called
        mock_install.assert_called_once_with(["numpy"])
        mock_file.write.assert_called_once_with("print('hello')")

        assert isinstance(result, ConsoleOutput)
        assert result.exit_code == 0

    def test_run_with_timeout(self) -> None:
        """Test run method with timeout."""
        with patch.object(self.session, "_execute_with_timeout") as mock_timeout:
            mock_timeout.return_value = ConsoleOutput(exit_code=0, stdout="success")

            self.session.run("print('hello')", timeout=5.0)

            mock_timeout.assert_called_once()
            args, kwargs = mock_timeout.call_args
            assert len(args) >= 1  # function
            assert "timeout" in kwargs
            assert abs(kwargs["timeout"] - 5.0) < 0.0001  # timeout value

    @patch.object(MockBaseSession, "_handle_timeout")
    def test_run_timeout_exception(self, mock_handle_timeout: Mock) -> None:
        """Test run method when timeout occurs."""
        with patch.object(self.session, "_execute_with_timeout") as mock_timeout:
            mock_timeout.side_effect = SandboxTimeoutError("Timeout occurred")

            with pytest.raises(SandboxTimeoutError):
                self.session.run("print('hello')", timeout=1.0)

            mock_handle_timeout.assert_called_once()


class TestBaseSessionContextManager:
    """Test BaseSession context manager functionality."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler()
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON)
            self.session = MockBaseSession(config)

    def test_context_manager_success(self) -> None:
        """Test successful context manager usage."""
        with (
            patch.object(self.session, "open") as mock_open,
            patch.object(self.session, "close") as mock_close,
        ):
            with self.session as session:
                assert session is self.session
                mock_open.assert_called_once()

            mock_close.assert_called_once()

    def test_context_manager_closes_after_failed_open(self) -> None:
        """Test that a session is closed when opening it fails."""
        with (
            patch.object(self.session, "open", side_effect=CommandFailedError("install pandsa", 1, "not found")),
            patch.object(self.session, "close") as mock_close,
            pytest.raises(CommandFailedError),
            self.session,
        ):
            pytest.fail("The block must not run")

        mock_close.assert_called_once_with()

    def test_context_manager_keeps_open_error_if_close_fails(self) -> None:
        """Test that an error in the cleanup does not replace the error of open()."""
        with (
            patch.object(self.session, "open", side_effect=CommandFailedError("install pandsa", 1, "not found")),
            patch.object(self.session, "close", side_effect=RuntimeError("container is gone")),
            pytest.raises(CommandFailedError, match="install pandsa"),
            self.session,
        ):
            pytest.fail("The block must not run")

    def test_context_manager_exception(self) -> None:
        """Test context manager when exception occurs."""
        with (
            patch.object(self.session, "open") as mock_open,
            patch.object(self.session, "close") as mock_close,
        ):
            with pytest.raises(ValueError):  # noqa: SIM117, PT012, PT011
                with self.session:
                    mock_open.assert_called_once()
                    raise ValueError

            mock_close.assert_called_once()


class TestBaseSessionOpenClose:
    """Test BaseSession open/close functionality."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        with patch.object(LanguageHandlerFactory, "create_handler") as mock_create_handler:
            mock_handler = MockLanguageHandler()
            mock_create_handler.return_value = mock_handler

            config = SessionConfig(lang=SupportedLanguage.PYTHON)
            self.session = MockBaseSession(config)

    def test_open_sets_state(self) -> None:
        """Test that open method sets correct state."""
        with patch.object(self.session, "_start_session_timer") as mock_timer:
            self.session.open()

            assert self.session.is_open is True
            mock_timer.assert_called_once()

    def test_close_sets_state(self) -> None:
        """Test that close method sets correct state."""
        with patch.object(self.session, "_stop_session_timer") as mock_timer:
            self.session.close()

            assert self.session.is_open is False
            mock_timer.assert_called_once()


class TestBaseSessionSecurityChecks:
    """Test security check functionality."""

    def test_security_violation_should_fail_high_severity(self) -> None:
        """Test that high severity violations cause immediate failure."""
        pattern = SecurityPattern(
            pattern="dangerous", description="Dangerous code", severity=SecurityIssueSeverity.HIGH
        )
        policy = SecurityPolicy(patterns=[pattern], severity_threshold=SecurityIssueSeverity.MEDIUM)
        config = SessionConfig(security_policy=policy)
        session = MockBaseSession(config)

        is_safe, violations = session.is_safe("dangerous code")

        assert is_safe is False
        assert len(violations) == 1
        assert violations[0].pattern == "dangerous"

    def test_restricted_library_installation(self) -> None:
        """Test that restricted libraries cannot be installed."""
        restricted_module = RestrictedModule(
            name="restricted_lib", description="Restricted library", severity=SecurityIssueSeverity.HIGH
        )
        policy = SecurityPolicy(restricted_modules=[restricted_module])
        config = SessionConfig(security_policy=policy)
        session = MockBaseSession(config)

        with pytest.raises(SecurityViolationError, match="Library restricted_lib is not allowed"):
            session.install(["restricted_lib"])
