"""The package's output contract: what calling one tool directly gives (`Tools.call`, the
`call` action on any toolset component).

Every model in __all__ has a JSON Schema snapshot in schemas/.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

__all__ = ["CallResult"]


class CallResult(BaseModel):
    """One tool call made directly, without a model: what was sent and what came back."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["call_result"] = "call_result"
    tool: str = Field(description="The tool's name.")
    arguments: dict[str, JsonValue] | str = Field(description="The arguments, exactly as given.")
    output: str = Field(description="What the model would see.")
    is_error: bool = Field(description="Whether the tool reported a failure.")
    details: dict[str, JsonValue] | None = Field(description="What the tool kept for later; never sent to a model.")
    duration: float = Field(description="Seconds the call took.")
