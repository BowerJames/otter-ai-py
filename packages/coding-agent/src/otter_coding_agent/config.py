"""The package's input contract: replacements for the coding agent's preset extensions."""

from typing import Annotated

from otter_agent_session.interfaces import Extension
from otter_core.config import BaseConfig
from pydantic import ConfigDict, Field, SkipValidation

__all__ = ["CodingPreset"]


class CodingPreset(BaseConfig):
    """Replacements for with_coding's preset extensions. A slot left out (None) keeps the default;
    an unknown slot is refused. The slots take any value: with_coding checks each is an extension
    (Extension is a Protocol, which can't be checked here)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, protected_namespaces=())

    model_extension: Annotated[
        Extension | None,
        SkipValidation,
        Field(description="Replaces the model extension; None: one over a catalog of zai-coding-plan and openai."),
    ] = None
    bash_extension: Annotated[
        Extension | None,
        SkipValidation,
        Field(description="Replaces the bash extension; None: otter_bash_extension's bash_extension(cwd)."),
    ] = None
