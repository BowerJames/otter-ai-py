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
```

## Local root directory

`local/` (gitignored) is where otter commands keep local, untracked working files. Code gets
it from `otter_core.paths.root_dir()`, which creates it on first use. It resolves, first match
wins, from the `OTTER_ROOT` env var, then `[tool.otter] root` in the nearest pyproject.toml
above the working directory (this repo's sets `root = "local"`), else an error.

- Resolve the root in `cli.py` and pass paths into services as arguments; services never
  call `root_dir()` themselves, so tests can hand them a `tmp_path`.
- Never write local working files anywhere else in the repo.

## Layout

```
packages/
├── core/      otter-core     shared foundations; imports no other otter package
├── cli/       otter-cli      the `otter` gateway; finds package CLIs via entry points
└── example/   otter-example  reference package: copy its structure, don't depend on it
```

## Package anatomy (copy packages/example)

```
packages/<name>/
├── pyproject.toml        description (becomes `otter --help` text), deps, entry points
├── configs/              committed config files (YAML preferred; .yml/.toml/.json also load)
├── src/otter_<name>/
│   ├── config.py         config models (subclass otter_core.config.BaseConfig), listed in __all__
│   ├── service.py        async logic; takes configs; never imports cli
│   ├── cli.py            thin cyclopts.App: config path -> load_config -> service -> print
│   ├── schemas/          generated JSON Schema snapshots; never edit by hand
│   └── py.typed
└── tests/                no __init__.py (pytest uses importlib mode, so names can repeat across packages)
```

Layers, enforced by import-linter: `cli -> service -> config`. A layer may import the ones
below it, never above.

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
- **CLI commands stay thin.** Async commands are fine (`async def`). No interactive prompts.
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

1. Copy `packages/example` to `packages/<name>`; rename `otter_example` -> `otter_<name>`
   everywhere, including both entry points in pyproject.toml.
2. Set `name`, `description` and dependencies in its pyproject.toml.
3. Root pyproject.toml, `[tool.importlinter]`: add `otter_<name>` to `root_packages`, to the
   layers contract's `containers`, and to the forbidden contracts' module lists.
4. `uv sync`, `uv run otter dev schemas`, `./scripts/check.sh`.

`packages/cli/tests/test_contracts.py` fails if steps 1–3 are incomplete (missing entry
points, description or import-linter coverage) or if schema snapshots are stale.
