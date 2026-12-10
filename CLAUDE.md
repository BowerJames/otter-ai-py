# otter_ai

A uv workspace of Python packages. Each package exposes a CLI that the `otter` gateway
mounts as a subcommand. Configs are the contract: we agree on a package's config models
first, then build the package behind them.

## Commands

```bash
uv sync                                  # install/update everything (all packages, dev tools)
./scripts/check.sh                       # everything below, in order; run before declaring work done
./scripts/typecheck.sh                   # mypy --strict, once per package
uv run lint-imports                      # import boundary contracts
uv run pytest                            # all tests (asyncio auto mode)
uv run otter --help                      # list package CLIs
uv run otter dev schemas                 # regenerate config JSON Schema snapshots
uv run otter dev root                    # print the local root directory and its source
uv run otter dev runs list               # recorded runs, newest first (--package, --status, --last N)
uv run otter dev runs clean --older-than 7d -y   # remove runs (--keep N, --status, --all, --dry-run)
```

## Local root directory

`local/` (gitignored) is where otter commands keep local, untracked working files. Code gets
it from `otter_core.paths.root_dir()`, which creates it on first use. It resolves, first match
wins, from the `OTTER_ROOT` env var, then `[tool.otter] root` in the nearest pyproject.toml
above the working directory (this repo's sets `root = "local"`), else an error.

- Resolve the root in `cli.py` and pass paths into services as arguments; services never
  call `root_dir()` themselves, so tests can hand them a `tmp_path`.
- Never write local working files anywhere else in the repo.

```
local/
├── .env                              secret values only; NEVER read, print or edit it
├── <package>/<command>/<name>.yaml   working configs: `otter <package> <command> <name>`
└── runs/                             run records (see below)
```

## Run records

In this repo every command run is recorded, so its output can be explored afterwards. The
command prints `[run: <path>]` to stderr as it starts and `[run ok|error|interrupted: <path>]`
as it ends; stdout is unchanged. To inspect a run you started, take its path from those
lines, never from `local/runs/latest`: a parallel run may have moved `latest` already.

```
local/runs/<package>/<command>/<YYYYMMDD-HHMMSS>-<config name>-<8 random chars>/
├── config.json     the loaded config; secrets appear as "**********"
├── events.jsonl    one event per line, flushed as each arrives (kept on crash or Ctrl-C)
└── run.json        RunRecord: argv, timings, status (ok | error | interrupted), error message
local/runs/latest   symlink to the most recent run, for people browsing by hand
```

Explore events with jq (a system tool, installed here; not managed by uv), e.g. the turn to
paste into a follow-up chat-completions config:
`jq -c 'select(.type == "message").message' <run path>/events.jsonl`

- On when `OTTER_RECORD` is 1/true/yes/on, else when the nearest pyproject.toml sets
  `[tool.otter] record = true` (this repo's does); off otherwise. `OTTER_RECORD=0` turns it
  off for one run. Outside the repo nothing is recorded and no root is needed.
- In a package's `cli.py`, wrap the service call in
  `otter_core.runs.recorder.open_run(runs_dir(), ...)` and call `run.record(event)` for each
  event (see packages/chat-completions). Services never record.
- Tests: the root conftest.py sets `OTTER_RECORD=0` for every test. A test that checks
  recording sets `OTTER_RECORD=1` and `OTTER_ROOT` to a `tmp_path`.
- Remove runs only with `otter dev runs clean`, never `rm`. It needs a selection
  (`--older-than`, `--keep N`, `--status` or `--all`), touches only verifiable run folders,
  keeps runs that may still be live, and repairs `latest`. Preview with `--dry-run`; agents
  must pass `-y`, and should not delete runs they didn't make without asking the user.

## One name everywhere

A package's name `<name>` is the same in every place, and a contract test enforces it:
`otter <name>` = `packages/<name>/` = distribution `otter-<name>` = module `otter_<name>`
(hyphens become underscores) = `cyclopts.App(name="<name>")` = `local/<name>/`.

## Configs by name

`otter <package> <command> <ref>`: a `<ref>` containing `/` or ending in .yaml/.yml/.toml/.json
is a path. Otherwise it is a name, resolved by
`otter_core.config.config_path(ref, package=..., folder=...)` to
`local/<package>/<folder>/<ref>.<suffix>`; two files with the same name and different
suffixes are an error. One folder per config model: usually the command's name (`stream/`),
or a name for a config that isn't a command's own, like model-catalog's `catalog/`.

## Secrets

Secret values live only in `local/.env`, which the gateway loads at startup (variables already
set in the shell win). Configs reference them by name and never contain them:

```python
from pydantic import Field

from otter_core.config import BaseConfig, EnvSecret

class StreamConfig(BaseConfig):
    api_key: EnvSecret = Field(description="API key, as an environment variable reference.")
```
```yaml
api_key: ${OPENROUTER_API_KEY}     # the only accepted form; a literal key is a validation error
```

- Loading resolves the reference into a pydantic `SecretStr`, which prints as `**********`.
- Services take the config; call `.get_secret_value()` only at the point of use (building
  the request header), never earlier, and never log or return the value.
- Tests build configs directly with `SecretStr("test-key")` instead of a reference.
- `BaseConfig` hides input values in validation errors, so a misplaced secret is not echoed.
- Agents are blocked from `.env` files: Read deny rules and a Bash hook
  (`scripts/hooks/block_dotenv.py`) in `.claude/settings.json`. The hook refuses any shell
  command whose text names a `.env` file. Ask the user to add or change secrets.

## Layout

```
packages/
├── core/      otter-core     shared foundations; imports no other otter package
├── cli/       otter-cli      the `otter` gateway; finds package CLIs via entry points
├── example/   otter-example  reference package: copy its structure, don't depend on it
├── chat-completions/  otter-chat-completions  streams chat completions via the openai SDK;
│              the reference for a package with output events and external I/O
├── anthropic-messages/  otter-anthropic-messages  streams Anthropic Messages API turns via the
│              anthropic SDK (content blocks, thinking signatures, prompt-cache breakpoints)
├── model-stream/  otter-model-stream  one turn through any protocol, with the conversation and
│              events in one neutral shape; an adapter per protocol over the two packages above;
│              ModelConfig + build_model give a model for any conversation
├── model-catalog/  otter-model-catalog  builds model-stream streams from models.dev data by
│              provider, model, protocol and thinking level; the reference for a package that
│              uses another package, and for package data (built-in providers/)
└── agent-loop/  otter-agent-loop  runs a Model with Tools until it answers; no CLI yet; owns
               the Model and Tool interfaces it consumes (interfaces.py)
```

Agent-facing code streams through model-stream (`model.stream(system_message=..., messages=...,
tools=...)`), not a protocol package: only it keeps the conversation the same whatever the
protocol, and the caller never needs to know which settings are behind it. A new protocol is a
new protocol package plus an adapter in `model-stream`.

## Package anatomy (copy packages/example)

```
packages/<name>/
├── pyproject.toml        description (becomes `otter --help` text), deps, entry points
├── configs/<command>/    tracked reference configs, no secrets (YAML preferred), each loaded by a test
├── src/otter_<name>/
│   ├── config.py         input models (subclass otter_core.config.BaseConfig), listed in __all__
│   ├── events.py         optional: output models (what the service yields/returns), listed in __all__
│   ├── service.py        async logic; takes configs; never imports cli
│   ├── cli.py            thin cyclopts.App: config_path -> load_config -> service -> print
│   ├── schemas/          generated JSON Schema snapshots of config and events; never edit by hand
│   └── py.typed
└── tests/                no __init__.py (pytest uses importlib mode, so names can repeat across packages)
```

Entry points in pyproject.toml: `otter.cli` `<name> = "otter_<name>.cli:app"`, and
`otter.schemas` `<name> = "otter_<name>.config"` plus, if present,
`"<name>.events" = "otter_<name>.events"`. Every model in those modules' `__all__` gets a snapshot.

Layers, enforced by import-linter: `cli -> render -> service -> config | events | interfaces`
(all optional but `service` and `config`). A layer may import the ones below it, never above;
`config`, `events` and `interfaces` sit side by side and must not import each other. A package
without a command (like agent-loop, for now) has no `cli.py` and registers only `otter.schemas`
entry points; add it to the import-linter contracts by hand, since the contract tests only
find packages through their CLI.

An interface belongs to the package that consumes it, in `interfaces.py`: Protocols for what it
is given (agent-loop's `Model` and `Tool`) plus the data types providers must use
(`ToolOutput`). Providers match the Protocols structurally and never import the consumer. `render.py` holds output
formatting that other packages may reuse (chat-completions' text and JSON renderers).

## Packages using packages

A package may import another package's `config`, `events`, `interfaces`, `render` and
`service`, never its `cli` (import-linter enforces it). Declare it as a workspace dependency. Build on the other
package's models rather than copying them: model-catalog's config reuses model-stream's
message, tool and caching models, and its service returns model-stream's `stream`.

Data that ships with a package (like model-catalog's built-in `providers/*.yaml`) lives inside
`src/otter_<name>/`, is tracked, and has a test that loads every file. Local files in
`local/<name>/` may layer over it, but never replace it silently: show where values came from.

## External APIs (see packages/chat-completions)

- The service takes an optional pre-built client (`client=None`); tests inject one backed by
  `httpx2.MockTransport` that replays recorded responses from `tests/fixtures/`. The default
  test run never touches the network.
- Record fixtures from the real API once, and check they contain no secrets before committing.
- Map the SDK's errors to an `OtterError` subclass carrying the provider's own message.
- Streaming services are async generators annotated `AsyncGenerator[Event]`; callers wrap them
  in `contextlib.aclosing(...)` so the HTTP stream closes as soon as they stop iterating.
- When output feeds a later input, also emit it whole in the input's shape. chat-completions
  ends each turn with a `message` event that is a valid assistant message for the next config.

## Conventions

- **Configs are the interface.** Change a config model only as part of an agreed interface
  change, then run `uv run otter dev schemas` and commit the snapshot diff with it.
- **Configs subclass `BaseConfig`**: unknown keys are errors and instances are frozen.
  Give every field a `Field(description=...)`; it feeds the schema and editor hints.
- **Load config files only with `otter_core.config.load_config(path, Model)`**. It picks
  the parser by suffix and raises `ConfigError` naming the file.
- **Errors the user can fix subclass `otter_core.errors.OtterError`.** The gateway prints
  them as `error: ...` and exits 2, without a traceback. Let real bugs raise normally.
- **Services are async and CLI-free**, so tests and other packages can call them directly.
- **CLI commands stay thin.** Async commands are fine (`async def`).
- **Commands never wait for input.** The one exception is a y/N confirmation before a
  destructive action, asked only when stdin is a terminal; without a terminal the command
  refuses (exit 2) unless `-y`/`--yes` is given. Every confirmation has `-y`.
- **Import from submodules** (`otter_core.config`, not `otter_core`). Package `__init__.py`
  files re-export nothing, which keeps `otter` startup from importing unused dependencies.
- **Workspace dependencies** go in `[project] dependencies` plus
  `[tool.uv.sources] <dist-name> = { workspace = true }`.
- **mypy is strict.** `# type: ignore` needs an error code and a reason.

## Testing

- pytest-asyncio runs in auto mode: write `async def test_...` with no decorator.
- Inside an async test, never call a sync entry point that runs `asyncio.run` (such as
  `otter_cli.main.main`). Await `app.run_async([...], result_action="return_value")` or
  the service function instead.
- Tests live next to their package in `packages/<name>/tests/`.
- Every committed config file should have a test that loads it.

## Adding a package

1. Copy `packages/example` to `packages/<name>`; rename `example` -> `<name>` and
   `otter_example` -> `otter_<name>` everywhere, including both entry points (named `<name>`)
   in pyproject.toml and `PACKAGE` in cli.py.
2. Set `name = "otter-<name>"`, `description` and dependencies in its pyproject.toml.
3. Root pyproject.toml, `[tool.importlinter]`: add `otter_<name>` to `root_packages`, to the
   layers contract's `containers`, and to the forbidden contracts' module lists. If it uses
   another package, add it to the "never cli" contract's `source_modules`.
4. `uv sync`, `uv run otter dev schemas`, `./scripts/check.sh`.

`packages/cli/tests/test_contracts.py` fails if steps 1–3 are incomplete (names that
disagree, missing entry points, description or import-linter coverage) or if schema
snapshots are stale.
