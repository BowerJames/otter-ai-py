"""How the standard conversion reads a streamed chunk: only the fields the chat-completions
standard defines and the conversion uses.

The stream itself is JSON, exactly as the provider sent it; these models read it. Anything else in
a chunk is allowed and left alone (a provider's own fields are its dialect's to read). A field the
standard lets a provider leave out is optional; one that is present but breaks the standard fails
validation, at that field.
"""

from pydantic import BaseModel, ConfigDict

__all__ = ["Chunk", "ChunkUsage"]


class _Read(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


class FunctionFragment(_Read):
    name: str | None = None
    arguments: str | None = None


class ToolCallFragment(_Read):
    index: int
    id: str | None = None
    function: FunctionFragment | None = None


class Delta(_Read):
    content: str | None = None
    tool_calls: list[ToolCallFragment] | None = None


class Choice(_Read):
    index: int = 0
    delta: Delta = Delta()
    finish_reason: str | None = None


class PromptDetails(_Read):
    cached_tokens: int | None = None


class CompletionDetails(_Read):
    reasoning_tokens: int | None = None


class ChunkUsage(_Read):
    prompt_tokens: int
    completion_tokens: int
    prompt_tokens_details: PromptDetails | None = None
    completion_tokens_details: CompletionDetails | None = None


class Chunk(_Read):
    choices: list[Choice] = []
    usage: ChunkUsage | None = None
