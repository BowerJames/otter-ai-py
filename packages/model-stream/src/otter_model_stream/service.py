"""Stream one turn through the config's protocol, as neutral events. Async and CLI-free.

    async with contextlib.aclosing(stream(config)) as events:
        async for event in events:
            ...

`build_model(model_config)` gives a model that streams turns of any conversation, so code that
runs conversations never needs to know which protocol or settings are behind it:

    model = build_model(model_config)
    async with contextlib.aclosing(model.stream(system_message=..., messages=..., tools=...)) as events:
        ...

The interface such code expects is its own to declare; this package only provides models that
fit it. Agent-loop's `Model` is a callable, so the `model` factory (a component
`component: otter_model_stream:model`) builds the bound `build_model(config).stream`.

Each protocol has an adapter with two halves: `prepare` turns the neutral conversation into the
protocol package's own StreamConfig (checked there), and the protocol's events are turned into
neutral ones as they arrive. The protocol packages do the actual streaming.

`neutral_streamer(streamer)` does the same for a protocol package's own streamer, built as a
component of its own:

    component: otter_model_stream:neutral_streamer
    config:
      streamer: !ref chat_completions:streamer:glm    # or an anthropic-messages streamer

Called like any model, it turns the neutral conversation and tools into the streamer's protocol,
and the streamer's events back into neutral ones.
"""

import json
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Annotated, Literal

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from pydantic import Field, JsonValue, TypeAdapter, ValidationError

import otter_anthropic_messages.events as am_events
import otter_anthropic_messages.service as am_service
import otter_chat_completions.events as cc_events
import otter_chat_completions.service as cc_service
from otter_anthropic_messages.config import Message as AnthropicMessage
from otter_anthropic_messages.config import StreamConfig as AnthropicStreamConfig
from otter_anthropic_messages.config import Tool as AnthropicTool
from otter_anthropic_messages.service import AnthropicMessagesStreamer
from otter_chat_completions.config import Message as ChatMessage
from otter_chat_completions.config import StreamConfig as ChatStreamConfig
from otter_chat_completions.config import Tool as ChatTool
from otter_chat_completions.service import ChatCompletionsStreamer
from otter_core.errors import OtterError
from otter_model_stream.config import Protocol as ProtocolName
from otter_model_stream.config import (
    AssistantMessage,
    Caching,
    ModelConfig,
    ReasoningBlock,
    StreamConfig,
    TextBlock,
    Tool,
    ToolCallBlock,
    ToolMessage,
    UserMessage,
)
from otter_model_stream.events import (
    Finish,
    FinishReason,
    Message,
    ReasoningDelta,
    ReplyBlock,
    ReplyMessage,
    ReplyReasoning,
    ReplyText,
    ReplyToolCall,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    Usage,
)

__all__ = [
    "Client",
    "ConfigModel",
    "ConversationMessage",
    "ModelStreamError",
    "NeutralStreamer",
    "PreparedConfig",
    "build_model",
    "neutral_streamer",
    "prepare",
    "stream",
]

PreparedConfig = ChatStreamConfig | AnthropicStreamConfig
"""A protocol package's own StreamConfig, ready for its service."""

Client = AsyncOpenAI | AsyncAnthropic
"""A pre-built SDK client for one of the protocols, for callers (and tests) that bring their own."""

RESERVED_REQUEST_KEYS = {
    "chat-completions": {"messages", "tools"},
    "anthropic-messages": {"messages", "tools", "system", "cache_control"},
}

JsonObject = dict[str, JsonValue]


class ModelStreamError(OtterError):
    """The neutral config can't be expressed in its protocol, or the protocol's settings are invalid."""


ConversationMessage = UserMessage | AssistantMessage | ToolMessage
"""A message of the neutral conversation."""


@dataclass(frozen=True)
class ConfigModel:
    """The model a ModelConfig describes. Build it with `build_model`, which checks its settings.
    `stream(...)` streams one turn of a conversation; wrap the result in contextlib.aclosing."""

    config: ModelConfig
    client: Client | None = None

    def stream_config(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> StreamConfig:
        """The StreamConfig for one turn: this model, plus the conversation."""
        try:
            return StreamConfig.model_validate(
                {
                    "model": self.config.model_dump(),
                    "system_message": system_message,
                    "messages": list(messages),
                    "tools": list(tools),
                }
            )
        except ValidationError as exc:
            raise ModelStreamError(f"invalid conversation: {exc}") from exc

    def stream(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> AsyncGenerator[StreamEvent]:
        config = self.stream_config(system_message=system_message, messages=messages, tools=tools)
        return stream(config, client=self.client)


def build_model(config: ModelConfig, *, client: Client | None = None) -> ConfigModel:
    """The model `config` describes. Its settings are checked against the protocol's own config
    now, so a mistake (or an unset API key) fails here rather than on the first turn."""
    model = ConfigModel(config, client)
    prepare(model.stream_config(system_message=None, messages=[UserMessage(role="user", content="(settings check)")]))
    return model



def model(
    protocol: Annotated[ProtocolName, Field(description="The protocol to use, named after its package.")],
    client: Annotated[
        dict[str, JsonValue],
        Field(description="The protocol's ClientConfig: base_url, api_key (an ${ENV_VAR} reference), timeout, max_retries."),
    ],
    request: Annotated[
        dict[str, JsonValue],
        Field(description="The protocol's RequestConfig without the conversation (no system, messages or tools)."),
    ],
    caching: Annotated[Caching | None, Field(description="Prompt-cache breakpoints (anthropic-messages only).")] = None,
) -> Callable[..., AsyncGenerator[StreamEvent]]:
    """A model: streams one turn of any conversation through `protocol` with these settings, when
    called as `model(system_message=..., messages=..., tools=...)`. The settings are checked
    against the protocol's own config now, so a mistake (or an unset API key) fails here."""
    try:
        config = ModelConfig(protocol=protocol, client=client, request=request, caching=caching)
    except ValidationError as exc:
        raise ModelStreamError(f"the model settings are invalid: {exc}") from exc
    return build_model(config).stream


ProtocolStreamer = ChatCompletionsStreamer | AnthropicMessagesStreamer
"""A protocol package's own streamer, which a NeutralStreamer adapts."""

_CHAT_MESSAGES = TypeAdapter(list[ChatMessage])
_CHAT_TOOLS = TypeAdapter(list[ChatTool])
_ANTHROPIC_MESSAGES = TypeAdapter(list[AnthropicMessage])
_ANTHROPIC_TOOLS = TypeAdapter(list[AnthropicTool])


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
                async for chat_event in chat_events:
                    if (event := _from_chat(chat_event)) is not None:
                        yield event
        else:
            anthropic_messages = _convert(
                _ANTHROPIC_MESSAGES, _anthropic_messages(list(messages)), "anthropic-messages messages"
            )
            anthropic_tools = _convert(_ANTHROPIC_TOOLS, _anthropic_tools(tools), "anthropic-messages tools")
            async with aclosing(
                streamer(system_message=system_message, messages=anthropic_messages, tools=anthropic_tools)
            ) as anthropic_events:
                async for anthropic_event in anthropic_events:
                    yield _from_anthropic(anthropic_event)

    async def aclose(self) -> None:
        """Close the streamer, and with it its SDK client."""
        await self._streamer.aclose()


def neutral_streamer(
    streamer: Annotated[
        ProtocolStreamer,
        Field(description="A protocol package's streamer: chat-completions or anthropic-messages."),
    ],
) -> NeutralStreamer:
    """A model that streams turns of the neutral conversation through `streamer`'s protocol."""
    return NeutralStreamer(streamer)


def _convert[T](adapter: TypeAdapter[list[T]], value: list[JsonValue], what: str) -> list[T]:
    try:
        return adapter.validate_python(value)
    except ValidationError as exc:
        raise ModelStreamError(f"the conversation can't be expressed as {what}: {exc}") from exc


def prepare(config: StreamConfig) -> PreparedConfig:
    """The protocol package's StreamConfig for `config`, checked by that package's own models.
    """
    settings = config.model
    if reserved := sorted(RESERVED_REQUEST_KEYS[settings.protocol] & settings.request.keys()):
        raise ModelStreamError(
            f"request sets {', '.join(reserved)}; for {settings.protocol} these come from system_message, messages, "
            "tools and caching"
        )
    try:
        if settings.protocol == "chat-completions":
            return ChatStreamConfig.model_validate(_chat_config(config, settings))
        return AnthropicStreamConfig.model_validate(_anthropic_config(config, settings))
    except ValidationError as exc:
        raise ModelStreamError(f"the {settings.protocol} settings are invalid: {exc}") from exc


async def stream(
    config: StreamConfig, *, client: Client | None = None
) -> AsyncGenerator[StreamEvent]:
    """Stream the turn `config` describes, as neutral events.

    Pass `client` to use a pre-built SDK client for the config's protocol (tests do, to replay
    recorded streams); otherwise the protocol package builds one and closes it when done.
    """
    prepared = prepare(config)
    if isinstance(prepared, ChatStreamConfig):
        if client is not None and not isinstance(client, AsyncOpenAI):
            raise TypeError("chat-completions needs an AsyncOpenAI client")
        async with aclosing(cc_service.stream(prepared, client=client)) as chat_events:
            async for chat_event in chat_events:
                if (event := _from_chat(chat_event)) is not None:
                    yield event
    else:
        if client is not None and not isinstance(client, AsyncAnthropic):
            raise TypeError("anthropic-messages needs an AsyncAnthropic client")
        async with aclosing(am_service.stream(prepared, client=client)) as anthropic_events:
            async for anthropic_event in anthropic_events:
                yield _from_anthropic(anthropic_event)


# --- chat-completions ------------------------------------------------------------------------

CHAT_FINISH: dict[str, FinishReason] = {
    "stop": "stop",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "length": "length",
    "content_filter": "refusal",
}


def _chat_config(config: StreamConfig, settings: ModelConfig) -> JsonObject:
    messages: list[JsonValue] = []
    if config.system_message is not None:
        messages.append({"role": "system", "content": config.system_message})
    messages.extend(_chat_messages(config.messages))
    request: JsonObject = {**settings.request, "messages": messages}
    if config.tools:
        request["tools"] = _chat_tools(config.tools)
    return {"client": settings.client, "request": request}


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


def _from_chat(event: cc_events.StreamEvent) -> StreamEvent | None:
    match event:
        case cc_events.TextDelta(text=text):
            return TextDelta(text=text)
        case cc_events.ReasoningDelta(text=text):
            return ReasoningDelta(text=text)
        case cc_events.ToolCallDelta():
            return ToolCallDelta(index=event.index, id=event.id, name=event.name, arguments=event.arguments)
        case cc_events.ToolCall():
            return ToolCall(id=event.id, name=event.name, arguments=event.arguments)
        case cc_events.Message(message=reply):
            blocks: list[ReplyBlock] = []
            if reply.reasoning_content:
                blocks.append(ReplyReasoning(text=reply.reasoning_content, protocol="chat-completions"))
            if reply.content:
                blocks.append(ReplyText(text=reply.content))
            blocks.extend(
                ReplyToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
                for call in reply.tool_calls or []
            )
            return Message(message=ReplyMessage(content=blocks))
        case cc_events.Finish(reason=reason, usage=usage):
            return Finish(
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


def _anthropic_config(config: StreamConfig, settings: ModelConfig) -> JsonObject:
    caching = settings.caching or Caching()
    tools = _anthropic_tool_fields(config.tools)
    request: JsonObject = {**settings.request, "messages": _anthropic_messages(config.messages)}
    system_marker = _cache_control(caching.system)
    if config.system_message is not None:
        system: JsonObject = {"type": "text", "text": config.system_message}
        if system_marker is not None:
            system["cache_control"] = system_marker
        request["system"] = [system]
    elif system_marker is not None and tools:
        tools[-1]["cache_control"] = system_marker
    if tools:
        request["tools"] = list[JsonValue](tools)
    if (conversation_marker := _cache_control(caching.conversation)) is not None:
        request["cache_control"] = conversation_marker
    return {"client": settings.client, "request": request}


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


def _cache_control(ttl: Literal["none", "5m", "1h"]) -> JsonObject | None:
    return None if ttl == "none" else {"type": "ephemeral", "ttl": ttl}


def _from_anthropic(event: am_events.StreamEvent) -> StreamEvent:
    match event:
        case am_events.TextDelta(text=text):
            return TextDelta(text=text)
        case am_events.ThinkingDelta(text=text):
            return ReasoningDelta(text=text)
        case am_events.ToolUseDelta():
            return ToolCallDelta(index=event.index, id=event.id, name=event.name, arguments=event.partial_json)
        case am_events.ToolUse():
            return ToolCall(id=event.id, name=event.name, arguments=event.input)
        case am_events.Message(message=reply):
            blocks: list[ReplyBlock] = []
            for block in reply.content:
                match block:
                    case am_events.ReplyText(text=text):
                        blocks.append(ReplyText(text=text))
                    case am_events.ReplyThinking():
                        blocks.append(
                            ReplyReasoning(text=block.thinking, protocol="anthropic-messages", signature=block.signature)
                        )
                    case am_events.ReplyRedactedThinking(data=data):
                        blocks.append(ReplyReasoning(protocol="anthropic-messages", encrypted=data))
                    case am_events.ReplyToolUse():
                        blocks.append(ReplyToolCall(id=block.id, name=block.name, arguments=block.input))
            return Message(message=ReplyMessage(content=blocks))
        case am_events.Finish(reason=reason, usage=usage):
            return Finish(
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
