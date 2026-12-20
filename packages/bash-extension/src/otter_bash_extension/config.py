"""The package's input contract: the arguments the model gives the bash tool."""

from typing import Annotated

from otter_core.config import BaseConfig
from pydantic import Field

__all__ = ["BashCall"]


class BashCall(BaseConfig):
    """One call of the bash tool."""

    command: Annotated[str, Field(min_length=1, description="The command, run with bash -c.")]
    timeout: Annotated[
        float | None,
        Field(default=None, gt=0, description="Seconds before the command is killed; None for the extension's default."),
    ] = None
