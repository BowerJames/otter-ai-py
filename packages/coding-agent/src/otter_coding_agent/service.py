"""A coding agent preset: gives a session factory model switching and bash.

    start = with_coding(chat_session, Path("/srv/repo"))
    session = await start(model, store)

    async def long_session(model: Model, store: SessionStore, extensions: list[Extension] = []) -> ChatSession:
        return await chat_session(model, store, extensions, limits=Limits(max_turns=50))

    repo_agent = with_coding(long_session, Path("/srv/repo"))

`with_coding(factory, cwd, preset)` takes any async function with chat_session's interface (an
`extensions` parameter is what it needs) and returns one whose sessions set up two extensions
first, before the ones given:

- the model extension (otter_chat_model_extension's `chat_model_extension(catalog)`): the `model` command
  switches models and `thinking` the thinking level, keys from the environment, and the session resumes on its last switch. The
  preset chooses the providers a coding agent offers: its catalog has zai-coding-plan's and
  openai's;
- the bash extension (otter_bash_extension's `bash_extension(cwd)`): a `bash` tool whose commands
  start in `cwd`.

Everything else is the wrapped function's: its signature, its type and its defaults (chat_session
sends an empty system message and allows 8 turns, so a factory for long tasks raises `limits`). It
adds no prompt of its own. It is chat-session's `with_extensions` with these two, so it stacks
like it: the innermost preset's extensions are set up first. Both extensions are made once, when
it is applied, and keep their state per session, so the result can build any number.

Either extension can be replaced through `preset` (config.py's CodingPreset): one built with the
extension's own factory and settings takes the default's place. A bash extension given in
`extensions` as well is refused as a duplicate tool; replace it through the preset instead.

`cwd` is fixed when it is applied. A `cwd` that doesn't exist, a slot that isn't an extension, and
a function that isn't async or has no `extensions` parameter are refused then.
"""

import inspect
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, TypeVar

from pydantic import Field

from otter_bash_extension.service import bash_extension
from otter_chat_catalog.interfaces import Provider
from otter_chat_catalog.service import catalog
from otter_chat_model_extension.service import chat_model_extension
from otter_chat_session.interfaces import Extension
from otter_chat_session.service import ChatSession, with_extensions
from otter_coding_agent.config import CodingPreset
from otter_core.errors import OtterError
from otter_openai.service import openai
from otter_zai_coding_plan.service import zai_coding_plan

__all__ = ["CodingAgentError", "with_coding"]

SessionFactory = TypeVar("SessionFactory", bound=Callable[..., Awaitable[ChatSession]])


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
    factory: Annotated[
        SessionFactory,
        Field(description="An async function with chat_session's interface: chat_session, or one wrapping it."),
    ],
    cwd: Annotated[Path, Field(description="The directory bash commands start in; it must exist.")],
    preset: Annotated[
        CodingPreset, Field(description="Replacements for the preset extensions; each left out keeps the default.")
    ] = CodingPreset(),
) -> SessionFactory:
    """`factory` with the model extension and a bash tool in `cwd` (or `preset`'s replacements) set
    up in every session it builds, before the extensions given."""
    name = getattr(factory, "__name__", type(factory).__name__)
    checked: object = factory  # iscoroutinefunction narrows what it checks, losing the type kept
    if not inspect.iscoroutinefunction(checked):
        raise CodingAgentError(f"with_coding wraps an async function like chat_session; {name} isn't one")
    if "extensions" not in inspect.signature(factory).parameters:
        raise CodingAgentError(
            f"with_coding wraps an async function like chat_session, with an extensions parameter; {name} has none"
        )
    given: object = preset  # the runtime guard
    if not isinstance(given, CodingPreset):
        raise CodingAgentError(f"with_coding: preset must be a CodingPreset, not {type(given).__name__}")
    models = _slot(preset, "model_extension")
    bash = _slot(preset, "bash_extension")
    return with_extensions(
        factory,
        [
            models if models is not None else chat_model_extension(catalog(_providers())),
            bash if bash is not None else bash_extension(cwd),
        ],
    )
