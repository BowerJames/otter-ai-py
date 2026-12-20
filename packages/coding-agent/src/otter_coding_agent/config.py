"""The package's input contract: replacements for the coding agent's preset extensions."""

from typing import Annotated

from otter_agent_session.interfaces import Extension
from otter_core.config import BaseConfig
from pydantic import ConfigDict, Field, SkipValidation

__all__ = ["CodingPreset"]


class CodingPreset(BaseConfig):
    """Replacements for coding_agent's preset extensions. A slot left out (None) keeps the default;
    an unknown slot is refused. The slots take any value: coding_agent checks each is an extension
    (Extension is a Protocol, which can't be checked here)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, protected_namespaces=())

    model_extension: Annotated[
        Extension | None,
        SkipValidation,
        Field(description="Replaces the model extension; None: otter_model_extension's model_extension()."),
    ] = None
    bash_extension: Annotated[
        Extension | None,
        SkipValidation,
        Field(description="Replaces the bash extension; None: otter_bash_extension's bash_extension(cwd)."),
    ] = None
