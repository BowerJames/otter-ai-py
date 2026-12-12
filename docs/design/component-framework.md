# Design: components, actions and runs

Status: built on the `component-framework` branch. This describes what is there.

## Why

otter's CLI was meant to be the place where we agree on what we are building and observe that it
behaves as intended. As packages were added it drifted:

- **Two ways to name a component.** Bare names inside a package (`model: glm-chat`), `package:name`
  across packages (`model-stream:glm-chat`), with two field types, two lookups and two error styles.
- **Building lived in `cli.py`.** Component builders sat in the CLI layer, so only commands could
  compose packages; Python code could not build `model-catalog:glm-chat` without importing a CLI
  module, which our own rules forbid.
- **A bespoke command per component.** `model-stream stream`, `model-catalog stream`,
  `scripted-model play` and `file-tools call` all meant "try this thing", with different names and
  config shapes.
- **Repeated plumbing.** Seven CLIs repeated load → resolve → inline → `open_run` → record and print.
- **Hidden inputs.** A relative `root: .` depended on the working folder, not on the config.

Loading, building, acting, recording and printing now live in one framework (`otter_core` and the
gateway), and packages declare only what they define.

## Concepts

**Component.** A saved configuration of something defined in the code. Together with the code, it
determines the built instance's behaviour up to the boundary of the application.

- The boundary is what lies outside the application: what an HTTP server replies, the contents of
  files a tool reads, secret values, models.dev's data, the clock.
- Everything inside is determined: a component's config, the code (including defaults and built-in
  data files such as model-catalog's providers) and nothing else. No working folder, no ambient
  state.
- A fixed stream is fully determined; a `model-stream:model` component is determined up to the HTTP
  call.

**Action.** One interaction with a built instance: a method called with arguments. Actions are how
we observe what an instance does.

**Run.** A component, built once, and a sequence of actions applied to that same instance in order.
The run file is the observation: what was built, what was done, and everything that came back. It
is the shared artifact we use to agree that something behaves as expected.

Behaviour over time is observed by sequencing, not by special actions. A fixed stream shows its
intent in one call; a scripted stream needs the same call three times, on the same instance, to
show calls 1, 2 and 3.

## Component files

```yaml
# local/components/scripted/repo-tour.yaml
component: scripted-model:scripted_stream            # a registered factory: <package>:<factory>
config:                                              # its arguments, checked against its signature
  streams:
    - !component scripted:fixed-stream:list-packages     # a component by reference
    - !component                                         # or written inline
      component: scripted-model:fixed_stream
      config: {events: [...]}
  after_last: error
```

- `component` names a **factory**; `config` holds its arguments, validated against its signature.
  The signature is the schema: types, defaults, and descriptions from
  `Annotated[..., Field(description=...)]`. A file has only these two keys.
- **`!component`** marks a value as a component, to be built and passed in as an instance. On a
  scalar it is a reference; on a mapping it is a component written inline. In JSON and TOML (and in
  run files) the same thing is the one-key mapping `{"!component": ...}`. Untagged values are always
  plain data, so a string can never be mistaken for a reference.

### References

A reference is a path with `:` between the parts: `a:b:c` is the file `local/components/a/b/c.yaml`
(or `.yml`, `.toml`, `.json`; two files that differ only by suffix are an error).

- No structure is prescribed: folders and depth are whatever we find useful
  (`scripted-model:fixed-stream:give-up`, `scripted:repo-tour`, `scratch`). The file's `component:`
  line says what it is.
- A path (containing `/` or ending in a config suffix) also works, absolute or relative to where the
  command runs.
- A missing reference lists what is nearby. Components that refer to each other in a cycle are an
  error.

### Where a component is expected

A factory (or method) parameter whose type is `Built[T]` takes a component, at any depth
(`list[Built[Model]]`, `Built[Catalog] | None`). Anything else in such a place is refused before
anything is built: "expected a component". Each `!component` builds a fresh instance.

### Paths

Every path in a config is absolute (`otter_core.config.AbsolutePath`); a relative path is an error.

## Factories

```python
# otter_scripted_model/service.py
from otter_core.components import Built, factory

@factory
def fixed_stream(events: Annotated[list[StreamEvent], Field(min_length=1, description="...")]) -> Model: ...

@factory
def scripted_stream(
    streams: Annotated[list[Built[Model]], Field(min_length=1, description="...")],
    after_last: Annotated[AfterLast, Field(description="...")] = "error",
) -> Model: ...
```

- **Registration:** `@factory` marks a function. Each package's `otter.factories` entry point,
  named after the package, names its `service` module; the framework collects the marked functions
  defined there. A factory's id is `<package>:<function name>`. Configs never contain import paths,
  so a config cannot import or call arbitrary code, and moving a function does not break configs.
- **Boundary inputs are not config.** A factory that needs something from outside its config takes
  a keyword-only `context: BuildContext` (the local root; `context.data_dir(package)`). It never
  appears in a schema or a config.
- **Async factories** are allowed; their result is awaited.
- **Schemas:** each factory gets `schemas/<factory>.component.schema.json`, the schema of a whole
  component file, generated from its signature by `uv run otter dev schemas`.
- **Checked before built.** Loading resolves every reference; checking finds every factory and
  validates every argument, nested components included. Only then does a run start, so mistakes
  (and a literal secret where a reference belongs) never reach a run file.

## Actions

```yaml
# local/actions/scripted/ask.yaml
method: __call__                 # the method to call on the built instance
args:                            # its arguments, checked against its signature
  system_message: Answer briefly.
  messages:
    - role: user
      content: What is in this repository?
```

- Every action is a file, referenced like a component but below `local/actions/`.
- `method` is any public method, dunder methods included (`__call__` for function-shaped instances
  such as every model, `__len__`, ...). A single leading underscore is private.
- `args` are validated against the method's signature; `Built[...]` arguments take components.
- Every action is checked against the built instance (method exists, arguments valid) before the
  first one runs; one that doesn't fit is recorded as that action's error.

## Running

```
uv run otter COMPONENT run --action ACTION [--action ACTION ...] [--json]
uv run otter scripted:repo-tour run -a scripted:play -a scripted:ask -a scripted:play
```

- A first argument that names a package (or `dev`) is that package's utility commands
  (`otter model-catalog update`); anything else is a component, and a component whose reference is
  also a package's name is given as a path.
- `run` builds the component once and applies the actions in order to that instance. It owns the
  run's id, where it is recorded, the markers between actions, and the output.

### How an action is observed

The framework looks at what the call **returned**, not at how the function was defined (a plain
`def` may return an async generator, as a scripted stream's call does):

| The call returns | Observed by | Recorded |
|---|---|---|
| an awaitable | awaiting it, then applying this table to the result | whatever it resolves to |
| an async iterator | iterating to the end, then closing it | one item per value |
| a sync iterator (generator) | iterating to the end, then closing it | one item per value, and its return value as the result |
| anything else (values, `None`, lists, models) | taking it as is | the result |

- Each action runs to completion before the next begins. One event loop serves the whole run.
- **Exceptions are observations.** An exception raised by the call or while iterating is recorded
  as the action's error, after any items it produced; the run then stops with status `error`.
  User-fixable errors (`OtterError`) print `error: ...` and exit 2.
- **Clean-up:** at the end of a run, even after an error, an instance with `aclose()` or `close()`
  is closed.

### Output

- Text: each item and each non-`None` result is printed as one line of JSON; `[action n: ACTION ·
  method]` goes to stderr before each action.
- `--json`: every line of the run file, on stdout.

## Run files

One file per run, in one flat folder, named by a random UUID:

```
local/runs/<uuid>.jsonl      the whole run, one line per record, flushed as each is written
local/runs/latest            symlink to the newest run file, for people browsing by hand
```

```json
{"kind": "run", "id": "…", "argv": ["otter", "scripted:repo-tour", "run", "-a", "scripted:play"], "started_at": "…"}
{"kind": "component", "component": "scripted-model:scripted_stream", "config": {"streams": [{"!component": {"component": "scripted-model:fixed_stream", "config": {"events": ["…"]}}}], "after_last": "error"}}
{"kind": "action", "action": 1, "method": "__call__", "args": {"system_message": null, "messages": []}}
{"kind": "built", "type": "function", "duration_seconds": 0.0}
{"kind": "start", "action": 1, "at": "…"}
{"kind": "item", "action": 1, "value": {"type": "text", "text": "Hel"}, "repr": null, "at": "…"}
{"kind": "result", "action": 1, "value": null, "repr": null, "items": 5, "duration_seconds": 0.0}
{"kind": "error", "action": 2, "type": "ScriptedModelError", "message": "call 4 of a scripted stream …", "duration_seconds": 0.0}
{"kind": "end", "status": "error", "error": "…", "ended_at": "…"}
```

- **Starting conditions first,** written before anything is built: the component fully resolved
  (every referenced component written inline as `{"!component": {...}}`) and each action fully
  resolved. So the plan is recorded even if the build fails (an `error` with `action: null`).
- **Configs, never file names.** Those files can change; a run describes what was built and done.
  References appear only in `argv`, as how the run was invoked.
- **Repeatable from the file alone,** up to the boundary: its component and action lines are
  everything needed to run the same experiment again.
- Values are pydantic models or JSON data; anything else is recorded as its `repr`, with `value`
  null. Secrets appear as their `${NAME}` references, since configs only ever hold references.
- `OTTER_RECORD` and `[tool.otter] record` switch recording as before. `otter dev runs list|clean`
  read and remove run files (filters: `--component`, `--status`, `--older-than`, `--keep`, `--all`);
  folders from the old layout are ignored.

## The packages

| Package | Factories | Utility commands |
|---|---|---|
| example | `greeter(name, style)` → Greeter (`greet(times)`, `greeted()`) | |
| model-stream | `model(protocol, client, request, caching)` → a model | |
| model-catalog | `catalog(providers, models, budget_tokens)` → Catalog (`resolve(...)`, `model(...)`, ...); `model(provider, model, catalog: Built[Catalog], protocol, thinking, overrides)` → a model | `update`, `list`, `show` (`--catalog COMPONENT`) |
| scripted-model | `fixed_stream(events)`, `scripted_stream(streams: list[Built[Model]], after_last)` → models | |
| tools | (none; `build_toolset` gives `Tools`: a sequence of tools with `call(name, arguments)` and `definitions()`) | |
| file-tools | `toolset(root: AbsolutePath, skip, tools)` → Tools | |
| agent-loop | `agent(model: Built[Model], tools: list[Built[Sequence[Tool]]], system_message, limits)` → Agent (`run(messages)`) | |
| chat-completions, anthropic-messages | none: models stream through model-stream | |

- Tracked reference components and actions live in `packages/<package>/configs/{components,actions}/`;
  tests see them as `<package>:...` references through a root that links each package's folders in.
  Every one is checked or loaded by a contract test.
- The protocol packages' old stream configs are test fixtures now.

## Later

- **Scenarios:** a file holding a component and a list of actions, run as one.
- **Replay:** run the same experiment again from a run file's starting conditions, and compare.
- **Actions that use earlier outputs:** e.g. stream, then continue with the model's reply appended.
- **`--keep-going`:** continue with the following actions after an error.
- **Renderer hook:** packages register a text printer for their own types (model-stream's for stream
  events), so `run` prints a model's output as prose rather than JSON lines.
- **More tags:** `!env NAME` for a secret (replacing `${NAME}`), `!var name` for a value the
  application provides, such as the project root. Until `!var`, a tracked config cannot name a
  folder inside the checkout portably: file-tools' reference toolset uses `/tmp`.

## Decisions

1. **Factory arguments are flat parameters.** The signature is the interface we agree on. A
   package's config models can still be the type of a parameter (example's `style: Style`).
2. **Actions are any public method, dunder methods included.** No marking.
3. **References are paths** under `local/components/` and `local/actions/`; no structure prescribed.
4. **Output is JSON lines for now.** A renderer hook is designed later.
5. **Components are marked, not guessed:** `!component` (or `{"!component": ...}`) in a config, and
   `Built[T]` in a signature.
6. **Every action is a file.** No inline actions on the command line.
7. **Runs are flat:** one `<uuid>.jsonl` per run.
