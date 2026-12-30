# llm-sandbox-floo

A community backend plugin for [LLM Sandbox](https://github.com/vndee/llm-sandbox), in the sense of that project's `INTEGRATIONS.md`: Floo is a hosted code-execution service, so this backend lives in a standalone plugin package rather than in LLM Sandbox core. The package depends on `llm-sandbox` (it is not a fork or a vendored copy) and on `floo-sandbox`, Floo's Python SDK. It is community-maintained by Floo; the listing implies no endorsement or guarantee from the LLM Sandbox maintainers.

Floo runs isolated code-execution sandboxes through its API: a sandbox's files live in a workspace, a micro-VM attaches while a command runs, and the sandbox keeps its files, env, and ID between machines. With this plugin, that sandbox is selectable from LLM Sandbox like any built-in backend.

## Install

```bash
pip install llm-sandbox-floo
```

## Sign in

Set a Floo API key in the environment. The Floo SDK reads `FLOO_API_KEY`; this plugin also accepts `FLOO_KEY` (the name Floo's platform documentation uses for the same key) or an `api_key=` argument to the session, and passes the value through to the SDK.

```bash
export FLOO_API_KEY="<your Floo API key>"
# For a personal key, also name the org the sandboxes are created in:
export FLOO_ORG_ID="<your org id>"
```

Floo offers a 7-day free trial.

## Use

Importing the plugin registers the `floo` backend through LLM Sandbox's public `register_backend` interface (core has no automatic third-party plugin discovery, so the import is the registration step). After that, select it by name:

```python
import llm_sandbox_floo  # noqa: F401  (registers the "floo" backend)

from llm_sandbox import SandboxSession

with SandboxSession(backend="floo", lang="python") as session:
    result = session.run("print('hello from Floo')")
    print(result.stdout)
```

Session arguments match the built-in container backends (`lang`, `workdir`, `security_policy`, timeouts, `skip_environment_setup`, `verbose`, `stream`), plus:

| Argument | Meaning |
|----------|---------|
| `api_key` | Floo API key; overrides the environment variables above. |
| `app_name` | Floo app sandboxes are created under (default `"llm-sandbox"`, created if missing). |
| `image` | Registry image for the sandbox, e.g. `"python:3.12-slim"`. Default: the Floo SDK's Debian image. There is no Dockerfile build step. |
| `container_id` | ID of an existing Floo sandbox to connect to instead of creating one. |
| `session_timeout` | Also used as the Floo sandbox lifetime, in seconds (default 300). |

A dict-valued `"environment"` entry in `runtime_configs` is passed as the sandbox's environment variables.

## How it maps to the Floo SDK

`SandboxFlooSession` is modeled on the built-in `SandboxDockerSession` and implements the same `BaseSession` / `ContainerAPI` contract on top of the `floo-sandbox` SDK (verified against `floo-sandbox` 0.2.0 source):

- `open()` does `App.lookup(app_name, create_if_missing=True)` and `Sandbox.create(app=..., image=..., timeout=..., env=...)`; `container_id` connects with `Sandbox.from_id(...)` instead.
- Command execution is `Sandbox.exec("sh", "-c", command, workdir=...)`; stdout/stderr are read from the returned process and its exit code comes from `wait()`.
- File copies use `Sandbox.filesystem` (`write_bytes` / `read_bytes`); copies out are returned as a tar archive, matching the contract `copy_from_runtime` expects from container backends.
- `close()` and timeout handling call `Sandbox.terminate()` (existing sandboxes connected by ID are left running).

Two honest limits: streaming callbacks receive each stream's full text in one invocation, because the exec path reads the SDK's streams to completion; and container pooling is not claimed in the registered `BackendCapabilities`, so `SandboxSession(pool=...)` rejects this backend like any other non-pooling backend.

## Verification status

The SDK calls in this plugin were written against the published `floo-sandbox` 0.2.0 source (read directly, not assumed from the Modal-shaped API it mirrors). A live run (`session.run(...)` against a real sandbox) needs a real Floo API key and is not part of CI, which is exactly why this backend is a plugin rather than core, per `INTEGRATIONS.md`.

## Disclosure

This plugin is written and maintained by Floo, the vendor of the service it integrates, as `INTEGRATIONS.md` asks contributors to disclose.

## License

MIT
