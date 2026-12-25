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
| `chat-completions` | Chat-completions models: the standard as written, with dialect points for providers that depart from it |
| `anthropic-messages` | Anthropic-messages models: the Messages standard as written (thinking, prompt caching) |
| `openai-responses` | Openai-responses models: the Responses standard, statelessly (reasoning carried across tool turns) |
| `audio-stream` | The audio model interface and the neutral events of a call, which audio protocol packages build on |
| `audio-core` | One call with an audio model: runs its tools, handles interruptions and keeps the transcript |
| `openai-realtime` | Openai-realtime audio models: the Realtime standard, as sessions over a WebSocket, or as an audio-stream `AudioModel` |
| `openai-live` | Openai-live audio models: the Live standard (full duplex), as sessions over a WebSocket, or as an audio-stream `AudioModel` |
| `model-stream` | The neutral conversation, events and model interface every protocol package builds on |
| `model-catalog` | Models chosen by provider, model, protocol and thinking level, routed to the provider packages it is given |
| `models-dev` | A saved copy of the parts of models.dev we use, updated and read with jq |
| `zai-coding-plan` | Z.ai's GLM Coding Plan as a provider: its models over chat-completions or anthropic-messages |
| `openai` | OpenAI as a provider: its current chat models over chat-completions or openai-responses, and its voice models |
| `agent-loop` | Runs a model with tools until it answers |
| `hooks` | A hook bus components emit hook points on |
| `agent-core` | A persistent agent that keeps a conversation and runs prompts in the background |
| `agent-session` | An agent-core agent recorded in a session store, extended by extensions |
| `model-extension` | An extension with a `model` command that switches models through the catalog it is given, a `thinking` command that changes the thinking level, and keeps each switch |
| `bash-extension` | An extension with a `bash` tool: one process per call, in a working directory, with a timeout and capped output |
| `coding-agent` | `with_coding(factory, cwd)`: gives a session factory model switching (over zai-coding-plan and openai) and a bash tool, each replaceable, and no prompt of its own |

Each package lives in `packages/<name>/` as distribution `otter-<name>` and module
`otter_<name>`.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync              # the packages, the development tools and otter-dev
./scripts/check.sh   # types (mypy --strict), import boundaries, tests
```

The tests never touch the network: API behaviour is replayed from recorded fixtures.

### otter-dev

Components are observed with [otter-dev](https://github.com/BowerJames/otter-dev-py), a separate
tool that builds components from files and records what they do. `uv sync` installs it from
GitHub at the release tag pinned in `pyproject.toml`.

## Secrets

API keys are read from the environment, never from files in the repo. Keep them in `.env` at the
project root (gitignored) and run with `uv run --env-file .env ...`. Name each provider's key by
its id in capitals, with `_` for anything but letters and digits, then `_API_KEY`: the
`zai-coding-plan` provider's is `ZAI_CODING_PLAN_API_KEY`. The model extension finds keys named
that way on its own.

## Working on it

`CLAUDE.md` describes the conventions in full: package anatomy, layers, factories, interfaces and
how runs are written.

## Licence

MIT: see [LICENSE](LICENSE).
