"""Container parent directories must stay POSIX whatever the host operating system is."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from llm_sandbox.core.mixins import FileOperationsMixin
from llm_sandbox.kubernetes import KubernetesContainerAPI, SandboxKubernetesSession

DEST = "/sandbox/data/input.txt"


class _Session(FileOperationsMixin):
    def __init__(self) -> None:
        self.container = MagicMock()
        self.container_api = MagicMock()
        self.verbose = False
        self.logger = MagicMock()
        self._ensure_directory_exists = MagicMock()
        self._ensure_ownership = MagicMock()


def _source(tmp_path: Path) -> str:
    source = tmp_path / "input.txt"
    source.write_text("data", encoding="utf-8")
    return str(source)


def test_copy_to_runtime_creates_posix_parent(tmp_path: Path) -> None:
    """The shared copy path creates the destination's parent inside the container."""
    session = _Session()

    session.copy_to_runtime(_source(tmp_path), DEST)

    session._ensure_directory_exists.assert_called_once_with("/sandbox/data")


def test_kubernetes_session_copy_creates_posix_parent(tmp_path: Path) -> None:
    """The Kubernetes session override creates the same parent."""
    session = SandboxKubernetesSession.__new__(SandboxKubernetesSession)
    session.container = "pod"
    session.container_name = "sandbox"
    session.container_api = MagicMock()
    session.verbose = False
    session.logger = MagicMock()

    with (
        patch.object(session, "_ensure_directory_exists") as ensure_directory,
        patch.object(session, "_ensure_ownership"),
    ):
        session.copy_to_runtime(_source(tmp_path), DEST)

    ensure_directory.assert_called_once_with("/sandbox/data")


def test_kubernetes_api_extracts_into_posix_parent(tmp_path: Path) -> None:
    """Both commands sent to the pod name the POSIX parent directory."""
    response = MagicMock()
    response.is_open.return_value = False
    response.returncode = 0
    api = KubernetesContainerAPI(MagicMock())

    with patch("llm_sandbox.kubernetes.stream", return_value=response) as pod_exec:
        api.copy_to_container("pod", _source(tmp_path), DEST, container_name="sandbox")

    commands = [call.kwargs["command"] for call in pod_exec.call_args_list]
    assert commands == [
        ["mkdir", "-p", "/sandbox/data"],
        ["tar", "xf", "-", "-C", "/sandbox/data"],
    ]


def test_kubernetes_api_archives_from_posix_parent() -> None:
    """Copying out of the pod names the POSIX parent directory."""
    response = MagicMock()
    response.is_open.return_value = False
    api = KubernetesContainerAPI(MagicMock())

    with patch("llm_sandbox.kubernetes.stream", return_value=response) as pod_exec:
        api.copy_from_container("pod", DEST, container_name="sandbox")

    archive_command = pod_exec.call_args_list[-1].kwargs["command"][-1]
    assert archive_command.startswith("tar -C /sandbox/data -cf - input.txt ")
