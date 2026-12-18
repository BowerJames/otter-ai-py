# otter-ai-py

A uv workspace of Python packages for building agents: models that stream a turn through any
protocol, an agent loop that runs a model with tools, and persistent agents whose conversations
live in a session store and grow through extensions (tools, hook handlers, commands, custom
messages, extension points and lifecycles).

Everything is built by plain factory functions from typed arguments, so components can be
composed in code or described in files.

## Packages

| Package | What it does |
|---|---|
| `core` | Shared foundations: `BaseConfig`, `load_config`, `OtterError` |
| `chat-completions` | Streams OpenAI-style chat completions |
| `anthropic-messages` | Streams Anthropic Messages API turns (thinking, prompt caching) |
| `model-stream` | One neutral conversation and event shape over any protocol |
| `model-catalog` | Models chosen by provider, model, protocol and thinking level |
| `agent-loop` | Runs a model with tools until it answers |
| `hooks` | A hook bus components emit hook points on |
| `agent-core` | A persistent agent that keeps a conversation and runs prompts in the background |
| `agent-session` | An agent-core agent recorded in a session store, extended by extensions |

Each package lives in `packages/<name>/` as distribution `otter-<name>` and module
`otter_<name>`.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync --no-group otter-dev     # the packages and the development tools
UV_NO_SYNC=1 ./scripts/check.sh  # types (mypy --strict), import boundaries, tests
```

The tests never touch the network: API behaviour is replayed from recorded fixtures.

### otter-dev

Components are observed with [otter-dev](https://github.com/BowerJames/otter-dev-py), a separate
tool that builds components from files and records what they do. It is installed from a sibling
checkout at `../otter-dev-py`; with it in place, a plain `uv sync` installs it too, and
`./scripts/check.sh` runs without `UV_NO_SYNC`.

## Secrets

API keys are read from the environment, never from files in the repo. Keep them in `.env` at the
project root (gitignored) and run with `uv run --env-file .env ...`.

## Working on it

`CLAUDE.md` describes the conventions in full: package anatomy, layers, factories, interfaces and
how runs are written.

## Licence

MIT: see [LICENSE](LICENSE).
