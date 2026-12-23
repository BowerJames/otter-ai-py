"""A coding agent preset: a decorator that gives a session factory model switching and bash.

    start = with_coding(Path("/srv/repo"))(agent_session)
    session = await start(model, store)

    @with_coding(Path("/srv/repo"))
    async def repo_agent(model: Model, store: SessionStore, extensions: list[Extension] = []) -> AgentSession:
        return await agent_session(model, store, extensions, limits=Limits(max_turns=50))

`with_coding(cwd, preset)` wraps any async function with agent_session's interface (an
`extensions` parameter is what it needs) so that its sessions set up two extensions first, before
the ones given:

- the model extension (otter_model_extension's `model_extension(catalog)`): the `model` command
  switches models, keys from the environment, and the session resumes on its last switch. The
  preset chooses the providers a coding agent offers: its catalog has zai-coding-plan's and
  openai's;
- the bash extension (otter_bash_extension's `bash_extension(cwd)`): a `bash` tool whose commands
  start in `cwd`.

Everything else is the wrapped function's: its signature, its type and its defaults (agent_session
sends an empty system message and allows 8 turns, so a factory for long tasks raises `limits`). It
adds no prompt of its own. It is agent-session's `with_extensions` with these two, so it stacks
like it: the extensions of the decorator nearest the function are set up first. Both extensions are made once, when
it is applied, and keep their state per session, so a decorated factory can build any number.

Either extension can be replaced through `preset` (config.py's CodingPreset): one built with the
extension's own factory and settings takes the default's place. A bash extension given in
`extensions` as well is refused as a duplicate tool; replace it through the preset instead.

`cwd` is fixed when the decorator is applied, so a directory known only at run time is applied
then: `await with_coding(cwd)(agent_session)(model, store)`. A `cwd` that doesn't exist, a slot
that isn't an extension, and a function that isn't async or has no `extensions` parameter are
refused when it is applied.
"""

import inspect
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, TypeVar

from pydantic import Field

from otter_agent_session.interfaces import Extension
from otter_agent_session.service import AgentSession, with_extensions
from otter_bash_extension.service import bash_extension
from otter_coding_agent.config import CodingPreset
from otter_core.errors import OtterError
from otter_model_catalog.interfaces import Provider
from otter_model_catalog.service import catalog
from otter_model_extension.service import model_extension
from otter_openai.service import openai
from otter_zai_coding_plan.service import zai_coding_plan

__all__ = ["CodingAgentError", "with_coding"]

SessionFactory = TypeVar("SessionFactory", bound=Callable[..., Awaitable[AgentSession]])


def _providers() -> list[Provider]:
    """The providers a coding agent offers by default: zai-coding-plan's and openai's."""
    return [zai_coding_plan(), openai()]


class CodingAgentError(OtterError):
    """with_coding can't be applied as asked."""


def _slot(preset: CodingPreset, name: str) -> Extension | None:
    given: object = getattr(preset, name)  # the runtime guard: the slots aren't validated
    if given is not None and not callable(given):
        raise CodingAgentError(f"with_coding: preset.{name} must be an extension, not {type(given).__name__}")
    return getattr(preset, name)  # type: ignore[no-any-return]  # checked just above


def with_coding(
    cwd: Annotated[Path, Field(description="The directory bash commands start in; it must exist.")],
    preset: Annotated[
        CodingPreset, Field(description="Replacements for the preset extensions; each left out keeps the default.")
    ] = CodingPreset(),
) -> Callable[[SessionFactory], SessionFactory]:
    """A decorator: the wrapped factory's sessions set up the model extension and a bash tool in
    `cwd` (or `preset`'s replacements) before the extensions given."""
    given: object = preset  # the runtime guard
    if not isinstance(given, CodingPreset):
        raise CodingAgentError(f"with_coding: preset must be a CodingPreset, not {type(given).__name__}")
    models = _slot(preset, "model_extension")
    bash = _slot(preset, "bash_extension")
    extensions = [
        models if models is not None else model_extension(catalog(_providers())),
        bash if bash is not None else bash_extension(cwd),
    ]

    def decorate(factory: SessionFactory) -> SessionFactory:
        name = getattr(factory, "__name__", type(factory).__name__)
        checked: object = factory  # iscoroutinefunction narrows what it checks, losing the type kept
        if not inspect.iscoroutinefunction(checked):
            raise CodingAgentError(f"with_coding wraps an async function like agent_session; {name} isn't one")
        if "extensions" not in inspect.signature(factory).parameters:
            raise CodingAgentError(
                f"with_coding wraps an async function like agent_session, with an extensions parameter; "
                f"{name} has none"
            )
        return with_extensions(*extensions)(factory)

    return decorate
