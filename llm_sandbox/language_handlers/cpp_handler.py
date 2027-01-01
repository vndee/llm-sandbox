import logging
import re
import shlex
from typing import TYPE_CHECKING, Any

from llm_sandbox.const import SupportedLanguage
from llm_sandbox.data import PlotOutput
from llm_sandbox.language_handlers.runtime_context import RuntimeContext
from llm_sandbox.security import validate_package_name

from .base import AbstractLanguageHandler, LanguageConfig

if TYPE_CHECKING:
    from .base import ContainerProtocol


class CppHandler(AbstractLanguageHandler):
    """Handler for C++ language."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        """Initialize the C++ handler."""
        super().__init__(logger)

        self.config = LanguageConfig(
            name=SupportedLanguage.CPP,
            file_extension="cpp",
            execution_commands=["g++ -std=c++17 {file} -o /tmp/a.out && /tmp/a.out"],
            package_manager="apt-get install",
            plot_detection=None,
        )

    def get_execution_commands(self, code_file: str, runtime_context: RuntimeContext | None = None) -> list[str]:
        """Get the execution commands for the C++ handler.

        Args:
            code_file: Path to the C++ file to compile
            runtime_context: Optional runtime context containing dynamic paths

        Returns:
            List of commands to compile and execute the C++ file

        """
        if runtime_context and runtime_context.workdir:
            output_path = f"{runtime_context.workdir}/a.out"
            return [f"g++ -std=c++17 -o {output_path} {code_file}", output_path]

        # Fall back to /tmp for backwards compatibility
        return [f"g++ -std=c++17 -o /tmp/a.out {code_file}", "/tmp/a.out"]

    def get_library_installation_command(self, library: str, runtime_context: RuntimeContext | None = None) -> str:
        """Get the library installation command for the C++ handler.

        Args:
            library: Name of the library to install
            runtime_context: Optional runtime context containing dynamic paths

        Returns:
            Command string to install the library

        """
        # Reject shell-metacharacters before interpolation (issue #162).
        library = validate_package_name(library, "cpp")
        quoted_library = shlex.quote(library)
        if runtime_context and runtime_context.workdir:
            # Use dynamic workdir from runtime context
            workdir = runtime_context.workdir
            return f"apt-get install -y {quoted_library} -o Dir::Cache={workdir}/apt-cache"

        # Fall back to /tmp for backwards compatibility
        return f"apt-get install -y {quoted_library}"

    def run_with_artifacts(
        self,
        container: "ContainerProtocol",
        code: str,
        libraries: list | None = None,
        enable_plotting: bool = True,  # noqa: ARG002
        output_dir: str = "/tmp/sandbox_plots",  # noqa: ARG002
        timeout: int = 30,
        **kwargs: Any,
    ) -> tuple[Any, list[PlotOutput]]:
        """Run C++ code without artifact extraction.

        C++ plot detection is not currently supported. This method
        runs the code normally and returns an empty list of plots.

        Future implementations could support:
        - ROOT framework for scientific plotting
        - Matplotlib-cpp for matplotlib bindings
        - Custom plotting libraries that generate image files

        Args:
            container: The container protocol instance to run code in
            code: The C++ code to execute
            libraries: Optional list of libraries to install before running
            enable_plotting: Whether to enable plot detection (ignored for C++)
            output_dir: Directory where plots should be saved (unused)
            timeout: Timeout for the code execution
            **kwargs: Additional keyword arguments (e.g., on_stdout, on_stderr callbacks).

        Returns:
            tuple: (execution_result, empty_list_of_plots)

        """
        self.logger.warning("C++ does not support plot extraction yet")
        result = container.run(code, libraries, timeout=timeout, **kwargs)
        return result, []

    def get_import_patterns(self, module: str) -> str:
        """Get the regex patterns for import statements.

        Regex to match #include directives for the given module.
        Covers:
            #include <module>
            #include "module"
        Handles variations in whitespace.
        Negative lookbehind and lookahead to avoid matching comments or parts of other words.

        Args:
            module (str): The name of the module to get the import patterns for.

        Returns:
            str: The regex patterns for import statements.

        """
        # For C++, module often refers to header files.
        # The pattern handles <header.h> or "header.h"
        # It also considers variations with .h, .hpp, or no extension if specified in module string
        module_name = re.escape(module)
        return rf'(?:^|\s)#include\s*(?:<{module_name}>|"{module_name}")(?=[\s;(#]|//|/\*|$)'

    @staticmethod
    def get_multiline_comment_patterns() -> str:
        """Get the regex patterns for multiline comments.

        Regex to match multiline comments.
        Handles variations in whitespace.

        Returns:
            str: The regex patterns for multiline comments.

        """
        return r"/\*[\s\S]*?\*/"

    @staticmethod
    def get_inline_comment_patterns() -> str:
        """Get the regex patterns for inline comments.

        Regex to match inline comments.
        Handles variations in whitespace.

        Returns:
            str: The regex patterns for inline comments.

        """
        return r"//.*$"
