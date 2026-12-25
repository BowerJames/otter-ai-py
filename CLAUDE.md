# otter-ai-py

A uv workspace of Python packages: models, tools and agents, each built by plain functions
(factories) from typed arguments. We observe what they build with **otter-dev**, a separate tool
(github.com/BowerJames/otter-dev-py, installed here from GitHub at a pinned release tag, in
pyproject.toml's `[tool.uv.sources]`): a **scenario** file names the components to build (each with an id, from a factory's
import path and its arguments), how they are wired together, and the actions to take on them in
order; `otter-dev run SCENARIO` builds them, takes the actions and records everything in one run
file. **Component** and **action** files keep large pieces out of scenarios.
Scenarios are how we agree on interfaces and check that things behave as intended.
otter-dev's README is the reference for its commands and file formats.

## Commands

```bash
uv sync                                  # install/update everything (all packages, dev tools, otter-dev)
./scripts/check.sh                       # everything below, in order; run before declaring work done
./scripts/typecheck.sh                   # mypy --strict, once per package, then conftest.py and tests/
uv run lint-imports                      # import boundary contracts
uv run pytest                            # all tests (asyncio auto mode)
uv run otter-dev run SCENARIO                        # build its components, take its actions in order
uv run otter-dev run SCENARIO --set ID=COMPONENT     # the same, with component ID built from another file
uv run otter-dev run ... --log-level info            # record info logs too, not only warnings and errors
uv run otter-dev rerun ID                            # run a recorded run again, with the code as it is now
uv run otter-dev root                    # print the local root directory and its source
uv run otter-dev runs list               # run files, newest first (--scenario, --component, --status, --last N)
uv run scripts/update_models_dev.py      # update models-dev's shipped copy of models.dev
uv run otter-dev runs clean --older-than 7d -y   # remove runs (--keep N, --status, --all, --dry-run)
```

## Local root directory

`local/` (gitignored) holds local, untracked working files. otter-dev finds it from
`OTTER_DEV_ROOT`, else `[tool.otter-dev] root` in this repo's pyproject.toml (`root = "local"`).

```
local/
├── scenarios/<a>/<b>.yaml        scenario files, run as a:b (any folders you like)
├── components/<a>/<b>/<c>.yaml   component files, used in a scenario as !ref a:b:c
├── actions/<a>/<b>.yaml          action files (a call and its args), used as action: a:b
├── scratch/<module>.py           code runs need but the framework doesn't ship, imported as scratch.<module>
└── runs/<scenario>_<time>_<id>.jsonl   otter-dev's run files
```

- Never write local working files anywhere else in the repo.
- Code that only exists to make runs (fake models that replay fixed events, demo tools, hook
  handlers) goes in `scratch/`, not in a package. Scratch code is importable only under
  otter-dev; no package or test may import it.
- Scenarios, components and actions are written by hand.
- **Never run `otter-dev clean` without asking first** (`--dry-run` is fine). It removes everything
  in `local/`: scenarios, components, actions, runs and all of `scratch/`. None of it is in git,
  so it can't be recovered. To remove only runs, use
  `otter-dev runs clean`.

## Scenarios

```yaml
# local/scenarios/stream/ask-glm.yaml
components:                                     # each entry: an id and how to build it
  catalog: !ref model_catalog:catalog:zai       # from a component file
  model: !component                             # or written here
    factory: otter_model_catalog:model          # a factory: <module>:<name>
    config:                                     # its arguments, checked against its signature
      catalog: !id catalog                      # the scenario's component with that id
      provider: zai-coding-plan
      model: glm-5.4
      protocol: chat-completions
      api_key: !secret ZAI_CODING_PLAN_API_KEY
      thinking: low
actions:                                        # in order; leave out to check only that it builds
  - target: model                               # the id of the component to act on
    call: __call__                              # any public method, dunders included; dotted paths reach attributes
    args:                                       # by name, or a list in order
      system_message: Answer briefly.
      messages: [{role: user, content: Hello}]
  - {target: model, action: stream:ask}         # the call and args from an action file
```
```yaml
# local/components/model_catalog/catalog/zai.yaml
factory: otter_model_catalog:catalog
config:
  providers: [!component {factory: otter_zai_coding_plan:zai_coding_plan}]
```
```yaml
# local/actions/stream/ask.yaml: an action file never says what it acts on
call: __call__
args:
  system_message: Answer briefly.
  messages: [{role: user, content: And again}]
```

- `!ref a:b:c` builds from a component file, `!component {factory: ..., config: ...}` builds one
  written in place, `!id NAME` is the scenario's component with that id, `!env NAME` passes an
  environment variable (recorded as its value), `!secret NAME` likewise (recorded as its name).
- Ids come only from a scenario's `components`. Each `!ref` and `!component` builds a fresh
  instance; a component with an id is built once, and every `!id` naming it gets that instance
  (in configs at any depth and in action args). To share something, or act on it, give it an entry
  under `components`, so whatever is shared shows in the scenario. A component or action file may
  use `!id NAME`, and then works in any scenario that has a NAME.
- `--set ID=a:b:c` builds one of a scenario's components from another component file, for one
  run: write a scenario once and run it against several implementations
  (`otter-dev run stream:ask-glm --set model=models:scripted`).
- A component's config and the code determine the instance up to the application's boundary
  (HTTP replies, file contents, secrets, models.dev data, the clock). No working-folder or ambient
  inputs: a path in a config is absolute, never relative to where the command runs.
- What a call returns decides how it is observed: awaitables are awaited, async and sync iterators
  run to the end (one item each), anything else is the result. Behaviour over time is observed by
  repeating actions on the same instance (listing an action again in `actions`).
- After the last action, the scenario's components are closed in reverse (`aclose()`/`close()`).

## Run files

In this repo every otter-dev run is recorded (`[tool.otter-dev] record = true`;
`OTTER_DEV_RECORD=0` turns it off for one run). The command prints `[run: <path>]` to stderr as
it starts and `[run ok|error|interrupted: <path>]` as it ends; take a run's path from those lines.

`local/runs/<scenario>_<time>_<id>.jsonl`, one JSON object per line: `run` (its id, start time,
scenario name and what `--set` gave) and `scenario` (the starting conditions: components and
actions written out in full, each `!ref` as the `!component` it named), then per action `start`,
its `item`s and a `result` or `error` (with type, message and traceback; an error can also come
while building or closing), and finally `end`. What the code logs through Python's `logging` is there too, as `log`
lines in order with the rest. Values, errors and logs are recorded as they are, so keep secrets out
of them. Explore with jq (a system tool, installed here; not managed by uv), e.g. the model's turns:
`jq -c 'select(.kind == "item" and .value.type == "assistant_message").value.message' <run file>`

- `otter-dev rerun ID` takes a run's id or enough of its start (the last part of the file name). It
  needs only the run file, but uses scratch code and packages as they are now; `!secret`s are read
  from the environment again, `!env`s are the values recorded.
- Exit codes: 0 ok, 1 the code under observation raised, 2 invalid input, 3 otter-dev crashed.
- Remove runs only with `otter-dev runs clean`, never `rm`. It needs a selection (`--older-than`,
  `--keep N`, `--status` or `--all`) and keeps runs that may still be live. Preview with
  `--dry-run`; agents must pass `-y`, and should not delete runs they didn't make without asking.
- Tests: the root conftest.py sets `OTTER_DEV_RECORD=0` for every test.

## Factories

```python
def agent_core(
    model: Annotated[Model, Field(description="A model: anything that streams a turn when called.")],
    tool_definitions: Annotated[list[ToolDefinition], Field(description="The tools the model is offered.")],
    tool_executor: Annotated[ToolExecutor, Field(description="Runs every tool call the model makes.")],
    limits: Annotated[Limits, Field(description="...")] = Limits(),
) -> AgentCore: ...
```

- Factories are plain functions defined in the package's `service.py` and exported from its
  `__init__.py` (in `__all__`), so components name them `otter_<name>:<function>`. Flat
  parameters, each `Annotated[..., Field(description=...)]`, typed with ordinary hints. A config
  model may be a parameter's type. They import nothing from otter-dev; the signature is the
  interface.
- Everything a factory needs comes through its parameters (model-catalog's `model` takes its API
  key as `api_key: !secret NAME`), never from the working folder or the environment. The
  one exception is model-extension's default key lookup (see Secrets).
- Check that what you are given fits your interface when you build (agent-core checks the model
  is callable), with an `OtterError` that says what was wrong.
- A factory may be async. Instances may have `aclose()`/`close()`; otter-dev calls it at the end.

## One name everywhere

A package's name `<name>` is the same in every place, and a contract test enforces it:
`packages/<name>/` = distribution `otter-<name>` = module `otter_<name>` (hyphens become
underscores).

## Secrets

Secret values live only in `.env` at the project root (gitignored; NEVER read, print or edit
it). A factory takes a secret as a `SecretStr` parameter; a component passes it by name with
`!secret`, so the run file records the name and never the value:

```python
def chat_completions_model(
    base_url: ..., api_key: Annotated[SecretStr, Field(description="API key; give it with !secret NAME.")], ...
) -> ChatCompletionsModel: ...
```
```yaml
api_key: !secret ZAI_CODING_PLAN_API_KEY
```

- One documented exception reads the environment itself: model-extension's
  `environment_api_keys()`, its default, takes a provider's key from the variable
  `api_key_variable(provider)` names (zai-coding-plan: `ZAI_CODING_PLAN_API_KEY`) when it builds a
  model, keeps it as a `SecretStr`, and logs only the variable's name. Keys given in config
  (`given_api_keys`, with `!secret`) come first when it is their fallback. Name variables in `.env`
  by that rule.
- otter-dev doesn't load `.env`; the variables must already be set when it runs
  (`uv run --env-file .env otter-dev run ...`).
- A `SecretStr` prints as `**********`. Call `.get_secret_value()` only at the point of use
  (building the SDK client), never earlier, and never log or return the value.
- Tests pass `SecretStr("test-key")`.
- `BaseConfig` hides input values in validation errors, so a misplaced secret is not echoed.
- Agents can't open `.env` files with the Read tool (deny rules in `.claude/settings.json`).
  Never print or read one any other way either; ask the user to add or change secrets.

## Layout

```
packages/
├── core/      otter-core     shared foundations: BaseConfig, load_config, OtterError; imports no
│              other otter package
├── model-stream/  otter-model-stream  the neutral conversation, events and `Model` interface every
│              protocol package builds on, and `Turn`, the shared builder of a turn's deltas and its
│              AssistantMessageEvent; it names no protocol and exports no factory. Reasoning records
│              its origin (`<provider>/<protocol>`, e.g. zai-coding-plan/anthropic-messages); its
│              opaque fields (id, signature, encrypted) need one and are valid only there
├── chat-completions/  otter-chat-completions  chat-completions as the standard writes it, via the
│              openai SDK: a `Transport` (sends a request's JSON, yields each streamed chunk as JSON
│              exactly as sent; the SDK keeps auth, retries and errors), the standard conversion
│              (neutral conversation to request, chunks to neutral events, read through tolerant
│              models in events.py), and `ChatCompletionsModel` joining them with request
│              `settings` (JSON), an `origin` and a `ChatDialect` (config.py: the points where a
│              provider departs from the standard; reasoning in and out), which every provider
│              states, `STANDARD` when it departs nowhere; the protocol names no provider and holds
│              no provider's recordings (those are tested in the provider package);
│              `chat_completions_model(base_url, api_key, settings, origin=None)` builds a standard one
├── anthropic-messages/  otter-anthropic-messages  the Messages standard, in the same shape via the
│              anthropic SDK: `Transport`, conversion, `AnthropicMessagesModel`; settings need
│              model and max_tokens; consecutive tool results go back in one user message; thinking
│              goes back only signed or redacted and only to its own origin; a content block it
│              doesn't know is refused; `anthropic_messages_model(...)` builds a standard one
├── openai-responses/  otter-openai-responses  the Responses standard, in the same shape via the
│              openai SDK, statelessly: each request sends the whole conversation with `store:
│              false` and `include: [reasoning.encrypted_content]` (the conversion's own fields),
│              so a turn's reasoning item (id, encrypted content) is sent back next time, to its
│              own origin only; the system message goes as `instructions`, a tool's unset `strict`
│              as false; items of the API's own tools are left out; `openai_responses_model(...)`
│              builds a standard one. In every protocol package: the conversion's own fields
│              (messages, tools, ...) win over settings, which can't set them; an event type it
│              doesn't know is skipped; one that breaks the standard raises, naming the endpoint,
│              the event's number and the field; a failed tool result goes to protocols without an
│              error flag as "Error: " + content; each request and event is logged at DEBUG
├── audio-stream/  otter-audio-stream  what model-stream is to text, for audio models: `AudioModel`
│              (`connect(system_message, tools, history)` opens a call) and `AudioConnection`
│              (`events()`, `send_audio`, `send_tool_result`, `report_played`, `aclose`), and the
│              events: `audio`, `user_transcript`, `model_transcript`, `tool_call`, `interrupted`
│              (drop what isn't played, then `report_played`: the ms played since the interruption
│              before, or the start), `error`, `closed` (last; why, and the usage in tokens or
│              seconds). No turns and no started/stopped talking: not every model has them.
│              Transcript pieces carry an `utterance` number, the order they belong in, which
│              isn't always the order they come in. Audio is 24 kHz 16-bit mono PCM both ways,
│              sent without pause at the pace of speech. Tools are model-stream's `Tool`; nothing
│              else is shared with text. It names no protocol and exports no factory
├── audio-core/  otter-audio-core  what agent-core is to text, for one call: `await audio_core(model,
│              tool_definitions, tool_executor, speaker, system_message, history, limits, hooks,
│              listeners)` opens it; `send_audio`, `transcript()` (utterances in order, `cut_off` when
│              interrupted, with their whole text: no API says which words were heard),
│              `wait_closed()`, `aclose()` (hang up). The voice goes to the Speaker (interfaces.py:
│              `play` queues, `stop` drops the queue and returns the ms played since the last stop;
│              both return at once), which the call stops at an interruption, telling the model.
│              Tools run in the background while both sides talk, through agent-loop's
│              `run_tool_call` (its executor, timeout and tool hooks); one that raises is logged and
│              the model told "the tool failed": unlike a text run, the call goes on. Listeners get
│              every event but the audio, each from its own queue. The end cancels running tools; the
│              last event is `closed` or `failed` (a lost connection). Nothing reconnects, and nothing
│              is stored
├── openai-realtime/  otter-openai-realtime  the Realtime standard for audio models, over a WebSocket
│              via the openai SDK. A session is held open by both sides, so this is not a
│              model-stream `Model`: audio agents get structures of their own, parallel to the text
│              ones. `openai_realtime_model(base_url, api_key, settings)`;
│              `await model.connect(session=None)` starts a `RealtimeSession` (the settings, with
│              `session` merged over them, once the server has taken them; what it refuses raises);
│              `events()` yields the standard's own events, typed (events.py: audio as bytes, base64
│              in JSON), to one reader at a time, until the session ends; an `error` is yielded, a
│              lost connection raises, an unknown type is logged and skipped; a method for each
│              common client event (`append_audio`, `create_item`, `create_response`,
│              `truncate_item`, ...) and `send` for any, each returning the event's id, which an
│              `error` about it names. Items, tools and settings are the protocol's own JSON.
│              Nothing reconnects (a new connection is a new session). Playback is the caller's:
│              after an interruption, `truncate_item` to what was heard. No WebRTC, SIP or
│              transcription sessions; no dialect yet. The websockets library logs the
│              Authorization header at DEBUG, so its logger is held at INFO: keep it so.
│              `openai_realtime_audio_model(...)` is the same as an audio-stream `AudioModel`:
│              turn detection must be on; the user's words come only if the settings name a
│              transcription model; the model is asked to go on once every tool call is answered
│              and nothing is being said; what follows an interruption in the same response is
│              dropped, and `report_played` cuts each reply to what was heard
├── openai-live/  otter-openai-live  the Live standard for audio models, in openai-realtime's shape
│              (sharing no code with it) via the openai SDK: `openai_live_model(base_url, api_key,
│              settings)`, `connect(session=None)` to a `LiveSession`, `events()`, a method for each
│              common client event, `send`. Full duplex: both sides speak at once, with no turns, no
│              event for the end of an utterance and none for an interruption; input audio must
│              keep coming, silence included. The model has no tools but delegates work, as
│              `settings.delegation` says: to the client (`session.delegation.created` doesn't say
│              what the work is: that is in the transcripts; answer with `append_commentary`, to be
│              said, or `append_thinking`, silently, under the delegation's id) or to a Responses
│              model the API runs (its events nested in `response.event`; take function calls from
│              `response.output_item.done`, answer each with `create_response_item`, then
│              `create_response`). `aclose()` sends `session.close` and waits (`close_timeout`) for
│              `session.closed`, which confirms the usage (seconds, a running total); what comes
│              meanwhile stays to be read; unconfirmed is logged as a warning. A connection that
│              ends without it raises. No WebRTC, SIP, sideband, fork or decision events; the
│              websockets logger is held at INFO here too.
│              `openai_live_audio_model(...)` is the same as an audio-stream `AudioModel`: one tool
│              at most (more are refused), described to the model in its system message (logged); each
│              delegation is a `tool_call` to it with arguments `{}`, as Live never says what it
│              wants: a tool reads that from the transcripts, whose last words can come after the
│              call. The result goes back as commentary (500 tokens at most). With no tool, a
│              delegation is answered at once with "That can't be done here." Utterances are told
│              apart by a pause on the speaker's own side; `interrupted` never comes and
│              `report_played` does nothing. Responses delegation is only in the protocol's own
│              `openai_live_model`
├── model-catalog/  otter-model-catalog  models chosen by provider, model, protocol and thinking
│              level, routed to the provider packages it is given: `catalog(providers)` (each id once)
│              lists their ids (`providers()`) and their own model summaries (`models(provider=None)`)
│              and sends `model(provider, model, *, protocol, api_key, thinking=None, overrides={})`
│              to the provider with that id, passing its errors on as they are; it refuses only a
│              provider it wasn't given. The component factory `model(catalog, ...)` takes the same,
│              protocol and api_key required. interfaces.py says what it asks of a provider
│              (Provider, Summary, ThinkingLevel), by shape: providers never import it. It knows no
│              provider itself, holds no key and reads nothing
├── models-dev/  otter-models-dev  a saved copy of the parts of models.dev we use, in models.dev's own
│              shape: `models_dev(path=<shipped copy>, source=<models.dev's api.json>)`; `query(jq)`
│              reads the copy and returns its one result (null for what isn't there; callers
│              validate it into types of their own), never using the network; `await update(jq)`
│              replaces the copy with a part of the whole (things left out, nothing moved or
│              changed, else refused and the copy left alone). Nothing of ours goes in it:
│              corrections belong to whoever reads it. The shipped copy, models-dev.json, is written
│              only by scripts/update_models_dev.py, whose KEPT says what to keep (each provider
│              package that reads it gives its own query), as a change to commit
├── zai-coding-plan/  otter-zai-coding-plan  Z.ai's GLM Coding Plan as a provider: `zai_coding_plan()`
│              gives one whose `models()` lists the plan's models (from models-dev's copy) and whose
│              `model(model, *, protocol, api_key, thinking=None, overrides={})` builds a model from
│              that protocol package's parts with Z.ai's endpoint, client options and request
│              settings, the origin zai-coding-plan/<protocol> and, over chat-completions, Z.ai's
│              dialect (ZAI_CHAT: reasoning in `reasoning_content`, both ways); the protocol is
│              required, the key comes with each call (no environment read, no secret held);
│              `zai_coding_plan(base_urls={protocol: url})` points a protocol elsewhere; thinking
│              levels map to the nearest reasoning_effort (chat-completions) or to thinking on/off
│              with a budget kept below the max_tokens sent (anthropic-messages), and what a level
│              became is logged; overrides are request fields applied last (objects merged; model,
│              api_key and base_url refused; an override of the thinking field replaces the level's)
├── openai/    otter-openai   OpenAI as a provider, in the same shape: `openai(base_url=None)` gives one whose
│              `models()` lists OpenAI's current chat models (from models-dev's copy) and whose
│              `model(...)` builds one over chat-completions or openai-responses (the one for
│              thinking with tools: some models refuse tools while thinking over chat); models
│              that can't chat (embedding, image) and deprecated ones are refused; no token limit is
│              set (reasoning counts against it); thinking maps to the nearest effort
│              (reasoning_effort over chat, reasoning.effort over responses; none -> the lowest
│              effort for a model that can't turn thinking off, nothing for a model that doesn't
│              reason); it speaks both standards, stating `STANDARD` over chat; origin
│              openai/<protocol>. Voice models have methods of their own: `audio_models()` lists them
│              (by hand in config.py, as models.dev has none) and
│              `audio_model(model, *, api_key, thinking=None, overrides={})` builds one as an
│              audio-stream `AudioModel` over the one protocol it speaks (openai-realtime or
│              openai-live); thinking and overrides (session settings) work the same, live models
│              have no levels, and over openai-realtime the user is transcribed by
│              gpt-4o-mini-transcribe unless an override changes it or turns it off (null). What is
│              the same for every provider of a protocol lives in the protocol package; what
│              differs by provider (endpoints, settings, thinking, dialect) in the provider
│              package. Each provider lists the protocols it speaks itself, and keeps its types and
│              knowledge to itself: providers share no code and don't import each other
├── agent-loop/  otter-agent-loop  runs a Model, offered tool definitions, until it answers,
│              sending every call to a ToolExecutor; owns the Model, ToolExecutor and HookBus
│              interfaces (interfaces.py); no factory: `service.run` is the loop (`abort`: an
│              asyncio.Event checked before each model call), used by agent-core; `run_tool_call` is one
│              call by itself, used by audio-core
├── hooks/     otter-hooks    a hook bus components emit hook points on: `hook_bus` (handlers per hook
│              name, run in order, first decision wins)
├── agent-core/  otter-agent-core  a persistent agent over agent-loop: `agent_core` keeps a
│              conversation and runs each prompt in the background (`prompt`, `is_idle`,
│              `wait_for_idle`, `abort`, `add_listener`, `messages`: the conversation so far, the
│              run in progress included, `add_custom_message`: already-formatted
│              messages queued like a prompt that join the conversation without a model call, and
│              survive the drops below, `set_model`: the model for runs that start afterwards, a
│              run in progress keeping its own); listeners receive a `user_message` as each prompt enters
│              the conversation, a `custom_message` as each custom message does, every loop event,
│              a RunFailed if a run raises, a PromptBlocked if `before_run` blocks a prompt, a
│              ModelChanged on `set_model`, and a PromptsDropped for queued prompts that will never run (after an abort, a failure or
│              a block)
├── agent-session/  otter-agent-session  an agent-core agent whose conversation lives in a
│              session store: `agent_session` (async) rebuilds it from the store's append-only
│              entries (SessionStore in interfaces.py: each entry a `type` and JSON `data`, the store knowing
│              nothing of either) and appends each message as it is added; it reads only its own
│              three types (conversation.py) and skips the rest, so others' entries can sit among them;
│              its tools, hook handlers, commands, custom message formatters and additions to the
│              system message come from extensions (async callables it sets up in order on an
│              ExtensionContext: `register_tool` and `on(hook, handler)`, whose tools and handlers
│              take a run context first (RunContext: the conversation so far, `abort`, `prompt` and
│              `add_custom_message`, nothing that waits, as the run waits for them; a HookContext
│              also names its hook), then the arguments or payload,
│              `register_command(name, handler)`, `register_formatter(custom_type, formatter)`,
│              `append_system_message(text)`, fixed for the session's life, so a prompt cache
│              keeps it); the ExtensionContext only registers, during setup: acting at runtime
│              goes through each primitive's own context; every context (setup's, a run's, a
│              command's agent) and the session have `store`, the session's entries read-only
│              (ReadOnlySessionStore), so state kept as custom messages comes back on resume;
│              extensions build on each other through extension points: one provides an object
│              under a typed Key at setup (`api.provide(KEY, value)`), later ones `get(KEY)` it
│              and add to it, in list order, and `api.after_setup(callback)` runs once all are
│              set up (a provider fixes what was added there); tools, handlers, commands and the
│              session can `get(KEY)` at runtime; what an extension acquires it releases through
│              `api.on_close(callback)` or `await api.enter(cm)`, run last first by
│              `session.aclose()` (or `async with`) once the run has stopped, and by a failed
│              build; a session collected unclosed only warns (ResourceWarning); `session.command(name, *args, **kwargs)`
│              runs a command's handler at once with an ExtensionCommandContext (its `agent` is
│              the session, plus `set_model`, which the session itself lacks, so models change
│              only through a command an extension provides; the change isn't stored); a command's agent, a tool's or hook's run context, or the session can
│              `add_custom_message(custom_type, content)`: the store
│              keeps id, type and content, and the type's formatter (synchronous, pure) makes it
│              what the model sees, as text or CustomUserText, CustomAssistantText and
│              CustomToolCall parts (tool call ids come from the custom message's id), each time
│              the session is built; the model, extensions and system message are arguments each
│              time, never stored (the system message defaults to "", sent as is; None sends none); tools, hook handlers and commands can `append_entry(type, data)`
│              of their own types (agent-session's three are refused), appended in the order asked
│              among the messages, and one extension may `api.set_model(model)` at setup to start
│              the session on it instead of the host's model; `with_extensions(factory, extensions)`
│              takes a function with agent_session's interface (agent_session or another preset) and returns one
│              whose sessions get the preset's extensions before the ones given (stacked, the
│              innermost first), keeping its signature for otter-dev; a preset's extensions are
│              called for every session built from it, so an extension keeps per-session state
│              inside its setup call, never on itself
├── model-extension/  otter-model-extension  an extension: `model_extension(catalog,
│              api_keys=None)` registers `model provider model protocol thinking`, which builds
│              the model with the `catalog` it is given (interfaces.py's ModelCatalog, such as
│              model-catalog's `catalog(providers)`: whoever composes the agent chooses the
│              providers, and the extension imports no provider package; an unknown provider is
│              refused before any key is looked up) and the provider's key from an ApiKeys lookup
│              (`environment_api_keys()` by default; `given_api_keys(keys, fallback)` for keys in
│              config first), switches to it and keeps the arguments as a `model_change` entry; `model` alone returns the current
│              switch (None: the host's model); `thinking level` switches to the same provider, model and
│              protocol at another level, kept as a whole `model_change` (refused on the host's model, which
│              it can't name), and `thinking` alone returns the current level; at setup the last `model_change` is built again and
│              the session starts on it, and one that can't be built, or has no protocol or level, fails the
│              build
├── bash-extension/  otter-bash-extension  an extension: `bash_extension(cwd, timeout=120,
│              max_output=30_000, env={}, inherit_env=False)` registers a `bash` tool: each call
│              runs `bash -c` as its own process in `cwd` (nothing carries between calls), in its
│              own process group, killed with everything it started on a timeout (the call's
│              `timeout`, else the extension's) or when the call is cancelled; what it leaves
│              running in the background is killed when it ends; output (stdout and stderr
│              together, UTF-8) is capped at `max_output` characters, keeping head and tail, and
│              read in chunks so memory stays bounded; a non-zero exit is a result, not an error
│              (is_error only for a timeout, bash not starting, or arguments that don't fit);
│              commands get PATH, HOME, LANG and TERM only (so not the agent's API keys), or
│              the whole environment with `inherit_env`, `env` laid over either; logs the command,
│              exit code and duration, never the output; a tool per session; NOT a sandbox:
│              commands run as the agent's user, and approval belongs in a `before_tool_call` hook
└── coding-agent/  otter-coding-agent  `with_coding(factory, cwd, preset=CodingPreset())`: takes
               any async function with agent_session's interface (an `extensions` parameter) and returns one
               whose sessions set up the model extension (over a catalog of zai-coding-plan and
               openai: the preset chooses a coding agent's providers) and `bash_extension(cwd)`
               first, then the extensions given; it is with_extensions with those two, so the result keeps the
               function's signature, type and defaults, adds no prompt, and stacks like it (the
               innermost first); `preset` (config.py's CodingPreset:
               `model_extension`, `bash_extension`) replaces either with one built by the caller;
               `cwd` is fixed when it is applied; a missing cwd, a slot that isn't an extension, and a
               function that isn't async or has no `extensions` are refused when applied
tests/         workspace contracts (tests/test_contracts.py)
```

agent-loop has no notion of a tool. It takes the definitions the model is offered
(`ToolDefinition`s) and a `ToolExecutor`, `await executor(call)` on the whole `ToolCallBlock`
(id, name, arguments as sent) returning a `ToolOutput`. Every call goes to the executor, a name
never offered or arguments that don't parse included: what those become is the executor's
choice, and nothing checks that the two halves agree. Coupling a definition with a call is the
caller's business: agent-session's `ExtensionTool` (a `definition` and `await tool(context,
arguments)`) is one, and the session is the executor over the registered tools. Failures the
model can act on are an output with `is_error=True`, never an exception. Tools refuse anything a
model should never reach.

A component that offers hook points takes an optional hook bus and emits on it:
`await hooks.emit(name, payload)` returns a decision (a JSON object) or None for no change. The
emitter names its hook points and defines their payloads and decisions; it declares a `HookBus`
Protocol in its own `interfaces.py` and yields an event per emit so runs show them (agent-core:
`before_run` may replace or block a prompt; agent-loop: `before_tool_call` may block a call,
`tool_result` may replace the result). One bus can serve several emitters: agent-core passes its bus
on to the loop. agent-session builds its bus from the handlers its extensions register, calling
each with a HookContext before the payload.

An event that adds a message to the conversation is named by the message's role and carries it
as it was added, in `message`: `user_message` (agent-core), `assistant_message` (model-stream; it ends
the turn, with the finish reason and the turn's usage, and its `message` is null for a turn with
no content), `tool_message` (agent-loop). Each `message` is the conversation's own type, so the
conversation is the `message` of each, in order, nulls left out, plus what each `custom_message`
(agent-core) became: that event names the custom message (id, type, content), not its messages. Deltas are `text_delta`,
`reasoning_delta` and `tool_call_delta`: a preview, abandoned if the turn fails; a tool call is
announced only in its turn's `assistant_message`. A run's `done` says only why it ended: its turns
are the `turn` events, its usage the sum of the `assistant_message` usages.

Agent-facing code streams through model-stream's neutral shape (`model(system_message=...,
messages=..., tools=...)`): every protocol package's model meets model-stream's `Model`, so the
conversation is the same whatever the protocol. A new protocol is a new protocol package (a
transport, the standard conversion and a model, built on model-stream); a provider that departs
from a protocol's standard fills that protocol's dialect points in its own package.

## Package anatomy

```
packages/<name>/
├── pyproject.toml        description, deps
├── src/otter_<name>/
│   ├── __init__.py       exports the factories (in __all__): their names in components
│   ├── config.py         config models and types (subclass otter_core.config.BaseConfig), in __all__
│   ├── events.py         optional: output models (what methods yield or return), in __all__
│   ├── interfaces.py     optional: Protocols for what the package consumes
│   ├── conversation.py   optional: data types config, events and interfaces share, in __all__
│   ├── service.py        async logic, the instances' classes and the factories
│   └── py.typed
└── tests/                no __init__.py (pytest uses importlib mode, so names can repeat across packages)
```

Layers, enforced by import-linter: `service -> config | events | interfaces -> conversation`
(all but config optional). A layer may import the ones below it, never above; `config`, `events` and
`interfaces` sit side by side and must not import each other. Data types more than one of them
needs go in `conversation.py` below them, which imports none of them (model-stream: the neutral
conversation, which its config takes and its events carry).

An interface belongs to the package that consumes it, in `interfaces.py`: Protocols for what it
is given (agent-loop's `Model` and `ToolExecutor`, both callables) plus the
data types providers must use (`ToolOutput`). Keep an interface as small as its use: if the
consumer only calls it, make it a callable Protocol, not an object with a method. Providers
match the Protocols structurally and never import the consumer.

## Packages using packages

A package may import another package's `config`, `events`, `interfaces` and `service`. Declare it
as a workspace dependency. Build on the other package's models rather than copying them.
Composition across packages normally happens in components (`model: !ref model_catalog:model:glm-chat-low`),
not imports. Provider packages (zai-coding-plan, openai) are the exception that proves it: each keeps
its own types and knowledge, shares no code with the others and imports none of them, and meets
model-catalog's interfaces by shape.

Data that ships with a package lives inside `src/otter_<name>/`, is tracked, and has a test that
loads it. models-dev's `models-dev.json` is written only by `scripts/update_models_dev.py`, never by
hand; what a provider knows beyond it is code in the provider package. Show where values came from.

## External APIs (see packages/chat-completions)

- The factory builds the SDK client; the instance's class takes a built one, so tests construct
  it with a client backed by `httpx2.MockTransport` that replays recorded responses from
  `tests/fixtures/`. The default test run never touches the network.
- Record fixtures from the real API once, and check they contain no secrets before committing.
- Map the SDK's errors to an `OtterError` subclass carrying the provider's own message.
- Streaming services are async generators annotated `AsyncGenerator[Event]`; callers wrap them
  in `contextlib.aclosing(...)` so the HTTP stream closes as soon as they stop iterating.
- When output feeds a later input, also emit it whole in the input's shape. A model turn ends with
  an event holding the whole turn (model-stream's `assistant_message`) that is a valid assistant
  message for the next conversation.

## Conventions

- **Signatures are the interface.** Change a factory's signature or a config model only as part of
  an agreed interface change.
- **Configs subclass `BaseConfig`**: unknown keys are errors and instances are frozen. Give every
  field and factory parameter a `Field(description=...)`.
- **Load a package's data files with `otter_core.config.load_config(path, Model)`.**
- **Errors the user can fix subclass `otter_core.errors.OtterError`**, with a message that says
  what was wrong. Let real bugs raise normally.
- **Services are async and CLI-free**, so tests and other packages can call them directly.
- **A package's `__init__.py` exports its factories and nothing else**: they are its public
  names for components. Code imports from submodules (`otter_core.config`,
  `otter_model_stream.service`).
- **Workspace dependencies** go in `[project] dependencies` plus
  `[tool.uv.sources] <dist-name> = { workspace = true }`.
- **mypy is strict.** `# type: ignore` needs an error code and a reason.

## Testing

- pytest-asyncio runs in auto mode: write `async def test_...` with no decorator.
- Tests live next to their package in `packages/<name>/tests/`; workspace-wide contracts live in
  `tests/`. Test factories and services by calling them directly.

## Adding a package

1. Create `packages/<name>/` with the anatomy above (a package of similar shape, such as
   hooks, is a good one to copy).
2. Set `name = "otter-<name>"`, `description` and dependencies in its pyproject.toml; export its
   factories from `__init__.py`.
3. Root pyproject.toml, `[tool.importlinter]`: add `otter_<name>` to `root_packages`, the layers
   contract's `containers`, and the core contract's `forbidden_modules`.
4. `uv sync`, `./scripts/check.sh`.

`tests/test_contracts.py` finds packages from `packages/*` and fails if steps 1–3 are incomplete
(names that disagree, a missing description, import-linter coverage).
