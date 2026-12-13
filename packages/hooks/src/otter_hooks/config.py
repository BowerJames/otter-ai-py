"""The package's input contract: the types its factories take."""

from typing import Annotated

from pydantic import Field

__all__ = ["HookName"]

HookName = Annotated[str, Field(min_length=1, description="A hook point's name, as its emitter names it.")]
"""A hook point's name, such as agent-loop's before_tool_call."""
