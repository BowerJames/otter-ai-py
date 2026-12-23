"""Models over the protocol packages, with the conversation and events in one neutral shape.
Async and CLI-free.

`neutral_streamer(streamer)` adapts a protocol package's own streamer, built as a component of
its own, into a model:

    factory: otter_model_stream:neutral_streamer
    config:
      streamer: !ref chat_completions:streamer:glm    # or an anthropic-messages or openai-responses streamer

Called like any model, `model(system_message=..., messages=..., tools=...)`, it turns the neutral
conversation and tools into the streamer's protocol, and the streamer's events back into neutral
ones; wrap the call in contextlib.aclosing. The interface code that runs conversations expects is
its own to declare (agent-loop's `Model` is a callable); this package only provides models that fit it.
"""

import json
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Annotated

from pydantic import Field, JsonValue, TypeAdapter, ValidationError

import otter_anthropic_messages.events as am_events
import otter_chat_completions.events as cc_events
import otter_openai_responses.events as or_events
from otter_anthropic_messages.config import Message as AnthropicMessage
from otter_anthropic_messages.config import Tool as AnthropicTool
from otter_anthropic_messages.service import AnthropicMessagesStreamer
from otter_chat_completions.config import Message as ChatMessage
from otter_chat_completions.config import Tool as ChatTool
from otter_chat_completions.service import ChatCompletionsStreamer
from otter_core.errors import OtterError
from otter_openai_responses.config import InputItem as ResponsesItem
from otter_openai_responses.config import Tool as ResponsesTool
from otter_openai_responses.service import OpenAIResponsesStreamer
from otter_model_stream.config import Tool
from otter_model_stream.conversation import (
    AssistantBlock,
    AssistantMessage,
    ReasoningBlock,
    TextBlock,
    ToolCallBlock,
    ToolMessage,
    UserMessage,
)
from otter_model_stream.events import (
    AssistantMessageEvent,
    FinishReason,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCallDelta,
    Usage,
)

__all__ = [
    "ConversationMessage",
    "ModelStreamError",
    "NeutralStreamer",
    "ProtocolStreamer",
    "neutral_streamer",
]

JsonObject = dict[str, JsonValue]


class ModelStreamError(OtterError):
    """The neutral conversation can't be expressed in the streamer's protocol."""


ConversationMessage = UserMessage | AssistantMessage | ToolMessage
"""A message of the neutral conversation."""


ProtocolStreamer = ChatCompletionsStreamer | AnthropicMessagesStreamer | OpenAIResponsesStreamer
"""A protocol package's own streamer, which a NeutralStreamer adapts."""

_CHAT_MESSAGES = TypeAdapter(list[ChatMessage])
_CHAT_TOOLS = TypeAdapter(list[ChatTool])
_ANTHROPIC_MESSAGES = TypeAdapter(list[AnthropicMessage])
_ANTHROPIC_TOOLS = TypeAdapter(list[AnthropicTool])
_RESPONSES_ITEMS = TypeAdapter(list[ResponsesItem])
_RESPONSES_TOOLS = TypeAdapter(list[ResponsesTool])


class NeutralStreamer:
    """A model over a protocol package's streamer: the neutral conversation goes in, neutral events
    come out. Built by neutral_streamer; closing it closes the streamer."""

    def __init__(self, streamer: ProtocolStreamer) -> None:
        self._streamer = streamer

    async def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> AsyncGenerator[StreamEvent]:
        """Stream one turn through the streamer's protocol, as neutral events."""
        streamer = self._streamer
        if isinstance(streamer, ChatCompletionsStreamer):
            chat_messages = _convert(_CHAT_MESSAGES, _chat_messages(messages), "chat-completions messages")
            chat_tools = _convert(_CHAT_TOOLS, _chat_tools(tools), "chat-completions tools")
            async with aclosing(
                streamer(system_message=system_message, messages=chat_messages, tools=chat_tools)
            ) as chat_events:
                async for event in _turn(_from_chat(raw) async for raw in chat_events):
                    yield event
        elif isinstance(streamer, OpenAIResponsesStreamer):
            items = _convert(_RESPONSES_ITEMS, _responses_items(messages), "openai-responses input items")
            responses_tools = _convert(_RESPONSES_TOOLS, _responses_tools(tools), "openai-responses tools")
            async with aclosing(
                streamer(system_message=system_message, messages=items, tools=responses_tools)
            ) as responses_events:
                async for event in _turn(_from_responses(responses_events)):
                    yield event
        else:
            anthropic_messages = _convert(
                _ANTHROPIC_MESSAGES, _anthropic_messages(list(messages)), "anthropic-messages messages"
            )
            anthropic_tools = _convert(_ANTHROPIC_TOOLS, _anthropic_tools(tools), "anthropic-messages tools")
            async with aclosing(
                streamer(system_message=system_message, messages=anthropic_messages, tools=anthropic_tools)
            ) as anthropic_events:
                async for event in _turn(_from_anthropic(raw) async for raw in anthropic_events):
                    yield event

    async def aclose(self) -> None:
        """Close the streamer, and with it its SDK client."""
        await self._streamer.aclose()


def neutral_streamer(
    streamer: Annotated[
        ProtocolStreamer,
        Field(description="A protocol package's streamer: chat-completions, anthropic-messages or openai-responses."),
    ],
) -> NeutralStreamer:
    """A model that streams turns of the neutral conversation through `streamer`'s protocol."""
    return NeutralStreamer(streamer)


@dataclass(frozen=True)
class _Ending:
    """How a protocol's turn ended: it becomes part of the turn's AssistantMessageEvent."""

    reason: FinishReason
    provider_reason: str | None
    usage: Usage | None


@dataclass(frozen=True)
class _Reply:
    """A protocol's whole message, as the conversation's assistant message (None if it is empty)."""

    message: AssistantMessage | None


def _reply(blocks: list[AssistantBlock]) -> _Reply:
    return _Reply(AssistantMessage(role="assistant", content=blocks) if blocks else None)


_Mapped = StreamEvent | _Reply | _Ending | None


async def _turn(mapped: AsyncIterator[_Mapped]) -> AsyncGenerator[StreamEvent]:
    """Pass the mapped events on, holding the protocol's whole message until its finish, which
    both protocols send last; together they are the turn's AssistantMessageEvent."""
    reply: _Reply | None = None
    async for item in mapped:
        if isinstance(item, _Reply):
            reply = item
        elif isinstance(item, _Ending):
            if reply is not None:
                yield AssistantMessageEvent(
                    message=reply.message, reason=item.reason, provider_reason=item.provider_reason, usage=item.usage
                )
        elif item is not None:
            yield item


def _convert[T](adapter: TypeAdapter[list[T]], value: list[JsonValue], what: str) -> list[T]:
    try:
        return adapter.validate_python(value)
    except ValidationError as exc:
        raise ModelStreamError(f"the conversation can't be expressed as {what}: {exc}") from exc


# --- chat-completions ------------------------------------------------------------------------

CHAT_FINISH: dict[str, FinishReason] = {
    "stop": "stop",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "length": "length",
    "content_filter": "refusal",
}


def _chat_messages(conversation: Sequence[ConversationMessage]) -> list[JsonValue]:
    messages: list[JsonValue] = []
    for message in conversation:
        match message:
            case UserMessage():
                messages.append({"role": "user", "content": message.content})
            case ToolMessage():
                content = f"Error: {message.content}" if message.is_error else message.content
                messages.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": content})
            case AssistantMessage():
                messages.append(_chat_assistant(message))
    return messages


def _chat_tools(tools: Sequence[Tool]) -> list[JsonValue]:
    return [{"type": "function", "function": _tool_fields(tool, "parameters")} for tool in tools]


def _chat_assistant(message: AssistantMessage) -> JsonObject:
    blocks = message.blocks()
    text = "".join(block.text for block in blocks if isinstance(block, TextBlock))
    # Chat completions takes reasoning back only as plain text; reasoning that depends on
    # another protocol's signature or encryption can't be sent here.
    reasoning = "".join(
        block.text
        for block in blocks
        if isinstance(block, ReasoningBlock) and block.signature is None and block.encrypted is None
    )
    calls: list[JsonValue] = [
        {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}
        for call in blocks
        if isinstance(call, ToolCallBlock)
    ]
    reply: JsonObject = {"role": "assistant"}
    if text:
        reply["content"] = text
    if reasoning:
        reply["reasoning_content"] = reasoning
    if calls:
        reply["tool_calls"] = calls
    return reply


def _from_chat(event: cc_events.StreamEvent) -> _Mapped:
    match event:
        case cc_events.TextDelta(text=text):
            return TextDelta(text=text)
        case cc_events.ReasoningDelta(text=text):
            return ReasoningDelta(text=text)
        case cc_events.ToolCallDelta():
            return ToolCallDelta(index=event.index, id=event.id, name=event.name, arguments=event.arguments)
        case cc_events.ToolCall():
            return None  # announced, complete, in the turn's AssistantMessageEvent
        case cc_events.Message(message=reply):
            blocks: list[AssistantBlock] = []
            if reply.reasoning_content:
                blocks.append(ReasoningBlock(type="reasoning", text=reply.reasoning_content, protocol="chat-completions"))
            if reply.content:
                blocks.append(TextBlock(type="text", text=reply.content))
            blocks.extend(
                ToolCallBlock(type="tool_call", id=call.id, name=call.function.name, arguments=call.function.arguments)
                for call in reply.tool_calls or []
            )
            return _reply(blocks)
        case cc_events.Finish(reason=reason, usage=usage):
            return _Ending(
                reason=CHAT_FINISH.get(reason or "", "other"),
                provider_reason=reason,
                usage=(
                    Usage(
                        input_tokens=usage.prompt_tokens,
                        output_tokens=usage.completion_tokens,
                        reasoning_tokens=usage.reasoning_tokens,
                    )
                    if usage is not None
                    else None
                ),
            )


# --- anthropic-messages ----------------------------------------------------------------------

ANTHROPIC_FINISH: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "refusal": "refusal",
}


def _anthropic_tool_fields(tools: Sequence[Tool]) -> list[JsonObject]:
    converted: list[JsonObject] = []
    for tool in tools:
        fields = _tool_fields(tool, "input_schema")
        fields.setdefault("input_schema", {"type": "object", "properties": {}})
        converted.append(fields)
    return converted


def _anthropic_tools(tools: Sequence[Tool]) -> list[JsonValue]:
    return list[JsonValue](_anthropic_tool_fields(tools))


def _anthropic_messages(messages: list[UserMessage | AssistantMessage | ToolMessage]) -> list[JsonValue]:
    converted: list[JsonValue] = []
    results: list[JsonValue] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            result: JsonObject = {"type": "tool_result", "tool_use_id": message.tool_call_id, "content": message.content}
            if message.is_error is not None:
                result["is_error"] = message.is_error
            results.append(result)
            continue
        if results:
            converted.append({"role": "user", "content": results})
            results = []
        if isinstance(message, UserMessage):
            converted.append({"role": "user", "content": message.content})
        elif blocks := _anthropic_blocks(message):
            converted.append({"role": "assistant", "content": blocks})
    if results:
        converted.append({"role": "user", "content": results})
    return converted


def _anthropic_blocks(message: AssistantMessage) -> list[JsonValue]:
    blocks: list[JsonValue] = []
    for block in message.blocks():
        match block:
            case TextBlock(text=text):
                blocks.append({"type": "text", "text": text})
            case ReasoningBlock() if block.protocol == "anthropic-messages":
                # Only reasoning this protocol signed can go back; anything else is dropped.
                if block.encrypted is not None:
                    blocks.append({"type": "redacted_thinking", "data": block.encrypted})
                elif block.signature is not None:
                    blocks.append({"type": "thinking", "thinking": block.text, "signature": block.signature})
            case ToolCallBlock():
                blocks.append({"type": "tool_use", "id": block.id, "name": block.name, "input": _input(block)})
    return blocks


def _input(call: ToolCallBlock) -> JsonValue:
    if isinstance(call.arguments, dict):
        return call.arguments
    try:
        parsed: JsonValue = json.loads(call.arguments or "{}")
    except ValueError as exc:
        raise ModelStreamError(f"tool call {call.id!r}: arguments are not valid JSON, which anthropic-messages needs") from exc
    if not isinstance(parsed, dict):
        raise ModelStreamError(f"tool call {call.id!r}: arguments must be a JSON object for anthropic-messages")
    return parsed


def _from_anthropic(event: am_events.StreamEvent) -> _Mapped:
    match event:
        case am_events.TextDelta(text=text):
            return TextDelta(text=text)
        case am_events.ThinkingDelta(text=text):
            return ReasoningDelta(text=text)
        case am_events.ToolUseDelta():
            return ToolCallDelta(index=event.index, id=event.id, name=event.name, arguments=event.partial_json)
        case am_events.ToolUse():
            return None  # announced, complete, in the turn's AssistantMessageEvent
        case am_events.Message(message=reply):
            blocks: list[AssistantBlock] = []
            for block in reply.content:
                match block:
                    case am_events.ReplyText(text=text):
                        if text:  # the API can send an empty text block; it says nothing
                            blocks.append(TextBlock(type="text", text=text))
                    case am_events.ReplyThinking():
                        blocks.append(
                            ReasoningBlock(
                                type="reasoning",
                                text=block.thinking,
                                protocol="anthropic-messages",
                                signature=block.signature,
                            )
                        )
                    case am_events.ReplyRedactedThinking(data=data):
                        blocks.append(ReasoningBlock(type="reasoning", protocol="anthropic-messages", encrypted=data))
                    case am_events.ReplyToolUse():
                        blocks.append(ToolCallBlock(type="tool_call", id=block.id, name=block.name, arguments=block.input))
            return _reply(blocks)
        case am_events.Finish(reason=reason, usage=usage):
            return _Ending(
                reason=ANTHROPIC_FINISH.get(reason or "", "other"),
                provider_reason=reason,
                usage=_anthropic_usage(usage) if usage is not None else None,
            )


def _anthropic_usage(usage: am_events.Usage) -> Usage:
    read = usage.cache_read_input_tokens or 0
    written = usage.cache_creation_input_tokens or 0
    return Usage(
        input_tokens=usage.input_tokens + read + written,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_input_tokens,
        cache_write_tokens=usage.cache_creation_input_tokens,
    )


# --- openai-responses ------------------------------------------------------------------------

RESPONSES_INCOMPLETE: dict[str, FinishReason] = {
    "max_output_tokens": "length",
    "content_filter": "refusal",
}


def _responses_items(conversation: Sequence[ConversationMessage]) -> list[JsonValue]:
    """The conversation as input items, each block of an assistant message in the order the model
    produced it: its reasoning goes back only if this protocol produced it with an id."""
    items: list[JsonValue] = []
    for message in conversation:
        match message:
            case UserMessage():
                items.append({"type": "message", "role": "user", "content": message.content})
            case ToolMessage():
                output = f"Error: {message.content}" if message.is_error else message.content
                items.append({"type": "function_call_output", "call_id": message.tool_call_id, "output": output})
            case AssistantMessage():
                for block in message.blocks():
                    match block:
                        case TextBlock(text=text):
                            items.append({"type": "message", "role": "assistant", "content": text})
                        case ReasoningBlock() if block.protocol == "openai-responses" and block.id is not None:
                            items.append({
                                "type": "reasoning",
                                "id": block.id,
                                "summary": [block.text] if block.text else [],
                                "encrypted_content": block.encrypted,
                            })
                        case ToolCallBlock():
                            items.append({
                                "type": "function_call",
                                "call_id": block.id,
                                "name": block.name,
                                "arguments": block.arguments,
                            })
    return items


def _responses_tools(tools: Sequence[Tool]) -> list[JsonValue]:
    return [{"type": "function", **_tool_fields(tool, "parameters")} for tool in tools]


async def _from_responses(events: AsyncIterator[or_events.StreamEvent]) -> AsyncGenerator[_Mapped]:
    """The protocol's events as neutral ones. A completed turn's reason depends on whether it made
    function calls, which its Message, sent before its Finish, says."""
    called = False
    async for event in events:
        match event:
            case or_events.TextDelta(text=text):
                yield TextDelta(text=text)
            case or_events.ReasoningDelta(text=text):
                yield ReasoningDelta(text=text)
            case or_events.ToolCallDelta():
                yield ToolCallDelta(index=event.index, id=event.id, name=event.name, arguments=event.arguments)
            case or_events.ToolCall():
                pass  # announced, complete, in the turn's AssistantMessageEvent
            case or_events.Message(output=output):
                blocks: list[AssistantBlock] = []
                for item in output:
                    match item:
                        case or_events.ReplyText(text=text):
                            if text:
                                blocks.append(TextBlock(type="text", text=text))
                        case or_events.ReplyReasoning():
                            blocks.append(
                                ReasoningBlock(
                                    type="reasoning",
                                    text="\n\n".join(item.summary or item.text),
                                    protocol="openai-responses",
                                    id=item.id,
                                    encrypted=item.encrypted_content,
                                )
                            )
                        case or_events.ReplyFunctionCall():
                            called = True
                            blocks.append(
                                ToolCallBlock(type="tool_call", id=item.call_id, name=item.name, arguments=item.arguments)
                            )
                yield _reply(blocks)
            case or_events.Finish(status=status, incomplete_reason=incomplete, usage=usage):
                reason: FinishReason
                if status == "completed":
                    reason = "tool_calls" if called else "stop"
                else:
                    reason = RESPONSES_INCOMPLETE.get(incomplete or "", "other")
                yield _Ending(
                    reason=reason,
                    provider_reason=incomplete or status,
                    usage=(
                        Usage(
                            input_tokens=usage.input_tokens,
                            output_tokens=usage.output_tokens,
                            cache_read_tokens=usage.cached_tokens,
                            cache_write_tokens=usage.cache_write_tokens,
                            reasoning_tokens=usage.reasoning_tokens,
                        )
                        if usage is not None
                        else None
                    ),
                )


# --- shared ----------------------------------------------------------------------------------


def _tool_fields(tool: Tool, schema_key: str) -> JsonObject:
    fields: JsonObject = {"name": tool.name}
    if tool.description is not None:
        fields["description"] = tool.description
    if tool.parameters is not None:
        fields[schema_key] = tool.parameters
    if tool.strict is not None:
        fields["strict"] = tool.strict
    return fields
