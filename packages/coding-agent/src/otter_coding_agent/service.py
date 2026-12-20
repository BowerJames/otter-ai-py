"""A coding agent: an agent session with model switching and a bash tool.

    session = await coding_agent(model, store, Path("."))
    await session.prompt("Fix the failing test.")
    await session.wait_for_idle()

coding_agent is agent_session with two extensions set up first, before the ones given:

- the model extension (otter_model_extension's `model_extension()`): the `model` command switches
  models through the catalog, keys from the environment, and the session resumes on its last switch;
- the bash extension (otter_bash_extension's `bash_extension(cwd)`): a `bash` tool whose commands
  start in `cwd`.

It adds no prompt of its own: `system_message` defaults to "" (sent, and empty), so the model works
from its own abilities and the tools' descriptions; a system message given is sent as given (None
sends none). Runs may take up to 50 model turns by default, as coding tasks take many steps.

Either preset extension can be replaced through `preset` (config.py's CodingPreset): one built with
the extension's own factory and settings takes the default's place, still before the extensions
given. A bash extension given in `extensions` as well as the preset's is refused as a duplicate
tool; replace it through the preset instead.

In a scenario:

    session: !component
      factory: otter_coding_agent:coding_agent
      config:
        model: !id model
        store: !id store
        cwd: /path/to/project
        preset:
          bash_extension: !component
            factory: otter_bash_extension:bash_extension
            config: {cwd: /path/to/project, timeout: 600}
"""

from pathlib import Path
from typing import Annotated

from pydantic import Field

from otter_agent_core.interfaces import Listener
from otter_agent_loop.config import Limits
from otter_agent_loop.interfaces import Model
from otter_agent_session.interfaces import Extension, SessionStore
from otter_agent_session.service import AgentSession, agent_session
from otter_bash_extension.service import bash_extension
from otter_coding_agent.config import CodingPreset
from otter_core.errors import OtterError
from otter_model_extension.service import model_extension

__all__ = ["CodingAgentError", "coding_agent"]


class CodingAgentError(OtterError):
    """The coding agent can't be built as asked."""


def _slot(preset: CodingPreset, name: str) -> Extension | None:
    given: object = getattr(preset, name)  # the runtime guard: the slots aren't validated
    if given is not None and not callable(given):
        raise CodingAgentError(f"preset.{name} must be an extension, not {type(given).__name__}")
    return getattr(preset, name)  # type: ignore[no-any-return]  # checked just above


async def coding_agent(
    model: Annotated[Model, Field(description="A model component: the session starts on it.")],
    store: Annotated[SessionStore, Field(description="A session store: empty for a new session, or one to resume.")],
    cwd: Annotated[Path, Field(description="The directory bash commands start in; it must exist.")],
    extensions: Annotated[
        list[Extension], Field(description="Extension components, set up after the preset's, in this order.")
    ] = [],  # noqa: B006  # validated into a fresh list for each component
    system_message: Annotated[
        str | None, Field(description="Sent as given; the default is empty, with no prompt of the agent's own. None sends none.")
    ] = "",
    limits: Annotated[Limits, Field(description="What each run may use before it stops.")] = Limits(max_turns=50),
    listeners: Annotated[
        list[Listener], Field(description="Listener components: each receives every event, as it happens.")
    ] = [],  # noqa: B006  # validated into a fresh list for each component
    preset: Annotated[
        CodingPreset, Field(description="Replacements for the preset extensions; each left out keeps the default.")
    ] = CodingPreset(),
) -> AgentSession:
    """An agent session with the model extension and a bash tool in `cwd`, then the extensions given."""
    given: object = preset  # the runtime guard
    if not isinstance(given, CodingPreset):
        raise CodingAgentError(f"preset must be a CodingPreset, not {type(given).__name__}")
    models = _slot(preset, "model_extension")
    bash = _slot(preset, "bash_extension")
    built = [
        models if models is not None else model_extension(),
        bash if bash is not None else bash_extension(cwd),
    ]
    return await agent_session(model, store, [*built, *extensions], system_message, limits, listeners)
