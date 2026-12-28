"""Check that the MCP registry entry in server.json describes a command that starts the server."""

import json
import sys
from pathlib import Path

if sys.version_info >= (3, 11):  # noqa: UP036
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).parents[1]
PACKAGE = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))["packages"][0]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_package_identifier_is_an_executable() -> None:
    """Registry clients run `uvx [runtimeArguments] <identifier>`, so the identifier must be a console script."""
    assert PROJECT["name"] == PACKAGE["identifier"]
    assert PROJECT["scripts"][PACKAGE["identifier"]] == PROJECT["scripts"]["llm-sandbox-mcp"]


def test_runtime_arguments_allow_a_pinned_version() -> None:
    """Clients may append `<identifier>@<version>`, which uvx rejects together with --from."""
    arguments = {argument["name"]: argument["value"] for argument in PACKAGE["runtimeArguments"]}

    assert arguments == {"--with": "llm-sandbox[mcp-docker]"}
    assert "mcp-docker" in PROJECT["optional-dependencies"]


def test_registry_base_url_is_omitted() -> None:
    """VS Code passes registryBaseUrl to uvx as --index-url, but https://pypi.org is not a package index."""
    assert "registryBaseUrl" not in PACKAGE
