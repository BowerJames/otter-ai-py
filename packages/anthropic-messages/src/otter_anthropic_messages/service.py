"""Stream one Messages API turn as typed events. Async and CLI-free: it takes the config.

    async with contextlib.aclosing(stream(config)) as events:
        async for event in events:
            ...

`aclosing` guarantees the HTTP stream is closed as soon as the caller stops iterating.
"""

from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack

import anthropic
from anthropic import AsyncAnthropic, Omit, omit
from anthropic.types import (
    AssistantMessageParam,
    CacheControlEphemeralParam,
    ContentBlock,
    MessageParam,
    RedactedThinkingBlockParam,
    TextBlockParam,
    ThinkingBlockParam,
    ThinkingConfigParam,
    ToolChoiceParam,
    ToolParam,
    ToolResultBlockParam,
    ToolUseBlockParam,
    UserMessageParam,
)
from anthropic.types import Usage as SDKUsage

from otter_anthropic_messages.config import (
    AssistantMessage,
    CacheControl,
    ClientConfig,
    RedactedThinkingBlock,
    StreamConfig,
    ThinkingAdaptive,
    ThinkingDisabled,
    ThinkingEnabled,
    TextBlock,
    ThinkingBlock,
    Tool,
    ToolChoiceAny,
    ToolChoiceAuto,
    ToolChoiceNone,
    ToolChoiceTool,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from otter_anthropic_messages.events import (
    Finish,
    Message,
    ReplyBlock,
    ReplyMessage,
    ReplyRedactedThinking,
    ReplyText,
    ReplyThinking,
    ReplyToolUse,
    StreamEvent,
    TextDelta,
    ThinkingDelta,
    ToolUse,
    ToolUseDelta,
    Usage,
)
from otter_core.errors import OtterError

__all__ = ["AnthropicMessagesError", "make_client", "stream"]


class AnthropicMessagesError(OtterError):
    """The API rejected the request, failed mid-stream, could not be reached, or sent a reply
    this package can't represent."""


def make_client(config: ClientConfig) -> AsyncAnthropic:
    """An SDK client for `config`. The API key is unwrapped here and nowhere else."""
    return AsyncAnthropic(
        base_url=str(config.base_url),
        api_key=config.api_key.get_secret_value(),
        timeout=config.timeout,
        max_retries=config.max_retries,
    )


async def stream(config: StreamConfig, *, client: AsyncAnthropic | None = None) -> AsyncGenerator[StreamEvent]:
    """Stream the turn `config` describes.

    Yields text, thinking and tool-call deltas as they arrive, then one ToolUse per tool call,
    then one Message holding the whole turn, then one Finish. Pass `client` to use a pre-built
    SDK client (tests do, to replay recorded streams); otherwise one is built from
    `config.client` and closed when the stream ends.
    """
    request = config.request
    base_url = config.client.base_url
    async with AsyncExitStack() as stack:
        if client is None:
            client = await stack.enter_async_context(make_client(config.client))
        try:
            async with client.messages.stream(
                model=request.model,
                max_tokens=request.max_tokens,
                messages=[_sdk_message(message) for message in request.messages],
                system=_sdk_system(request.system),
                tools=[_sdk_tool(tool) for tool in request.tools] if request.tools is not None else omit,
                tool_choice=_sdk_tool_choice(request.tool_choice),
                thinking=_sdk_thinking(request.thinking),
                cache_control=_sdk_cache(request.cache_control) if request.cache_control is not None else omit,
                stop_sequences=_given(request.stop_sequences),
                extra_body=request.extra_body or None,
            ) as response:
                async for event in response:
                    match event.type:
                        case "content_block_start" if event.content_block.type == "tool_use":
                            block = event.content_block
                            yield ToolUseDelta(index=event.index, id=block.id, name=block.name)
                        case "content_block_delta":
                            delta = event.delta
                            if delta.type == "text_delta" and delta.text:
                                yield TextDelta(index=event.index, text=delta.text)
                            elif delta.type == "thinking_delta" and delta.thinking:
                                yield ThinkingDelta(index=event.index, text=delta.thinking)
                            elif delta.type == "input_json_delta" and delta.partial_json:
                                yield ToolUseDelta(index=event.index, partial_json=delta.partial_json)
                final = await response.get_final_message()
        except anthropic.APIStatusError as exc:
            detail = _provider_message(exc.body) or exc.message
            raise AnthropicMessagesError(f"{base_url}: HTTP {exc.status_code}: {detail}") from exc
        except anthropic.APIConnectionError as exc:
            raise AnthropicMessagesError(f"cannot reach {base_url}: {exc}") from exc
        except anthropic.APIError as exc:
            raise AnthropicMessagesError(f"{base_url}: {exc.message}") from exc
    blocks = [_reply_block(content, base_url) for content in final.content]
    for index, reply in enumerate(blocks):
        if isinstance(reply, ReplyToolUse):
            yield ToolUse(index=index, id=reply.id, name=reply.name, input=reply.input)
    yield Message(message=ReplyMessage(content=blocks))
    yield Finish(reason=final.stop_reason, usage=_usage(final.usage))


def _provider_message(body: object) -> str | None:
    """The provider's own error text: `{"type": "error", "error": {"message": ...}}`, or plain text."""
    if isinstance(body, dict):
        error = body.get("error", body)
        message = error.get("message") if isinstance(error, dict) else None
        return message if isinstance(message, str) and message else None
    return body.strip() or None if isinstance(body, str) else None


def _given[T](value: T | None) -> T | Omit:
    """Unset config fields are left out of the request, rather than sent as null."""
    return omit if value is None else value


def _sdk_cache(marker: CacheControl) -> CacheControlEphemeralParam:
    param = CacheControlEphemeralParam(type="ephemeral")
    if marker.ttl is not None:
        param["ttl"] = marker.ttl
    return param


def _sdk_text(block: TextBlock) -> TextBlockParam:
    param = TextBlockParam(type="text", text=block.text)
    if block.cache_control is not None:
        param["cache_control"] = _sdk_cache(block.cache_control)
    return param


def _sdk_system(system: str | list[TextBlock] | None) -> str | list[TextBlockParam] | Omit:
    if system is None:
        return omit
    return system if isinstance(system, str) else [_sdk_text(block) for block in system]


def _sdk_message(message: UserMessage | AssistantMessage) -> MessageParam:
    if isinstance(message, UserMessage):
        if isinstance(message.content, str):
            return UserMessageParam(role="user", content=message.content)
        return UserMessageParam(role="user", content=[_sdk_user_block(block) for block in message.content])
    if isinstance(message.content, str):
        return AssistantMessageParam(role="assistant", content=message.content)
    return AssistantMessageParam(role="assistant", content=[_sdk_assistant_block(block) for block in message.content])


def _sdk_user_block(block: TextBlock | ToolResultBlock) -> TextBlockParam | ToolResultBlockParam:
    if isinstance(block, TextBlock):
        return _sdk_text(block)
    param = ToolResultBlockParam(
        type="tool_result",
        tool_use_id=block.tool_use_id,
        content=block.content if isinstance(block.content, str) else [_sdk_text(text) for text in block.content],
    )
    if block.is_error is not None:
        param["is_error"] = block.is_error
    if block.cache_control is not None:
        param["cache_control"] = _sdk_cache(block.cache_control)
    return param


def _sdk_assistant_block(
    block: TextBlock | ThinkingBlock | RedactedThinkingBlock | ToolUseBlock,
) -> TextBlockParam | ThinkingBlockParam | RedactedThinkingBlockParam | ToolUseBlockParam:
    match block:
        case TextBlock():
            return _sdk_text(block)
        case ThinkingBlock():
            return ThinkingBlockParam(type="thinking", thinking=block.thinking, signature=block.signature)
        case RedactedThinkingBlock():
            return RedactedThinkingBlockParam(type="redacted_thinking", data=block.data)
        case ToolUseBlock():
            param = ToolUseBlockParam(type="tool_use", id=block.id, name=block.name, input=dict(block.input))
            if block.cache_control is not None:
                param["cache_control"] = _sdk_cache(block.cache_control)
            return param


def _sdk_tool(tool: Tool) -> ToolParam:
    param = ToolParam(name=tool.name, input_schema=dict(tool.input_schema))
    if tool.description is not None:
        param["description"] = tool.description
    if tool.strict is not None:
        param["strict"] = tool.strict
    if tool.cache_control is not None:
        param["cache_control"] = _sdk_cache(tool.cache_control)
    return param


def _sdk_tool_choice(
    choice: ToolChoiceAuto | ToolChoiceAny | ToolChoiceTool | ToolChoiceNone | None,
) -> ToolChoiceParam | Omit:
    if choice is None:
        return omit
    param: ToolChoiceParam
    match choice:
        case ToolChoiceAuto():
            param = {"type": "auto"}
        case ToolChoiceAny():
            param = {"type": "any"}
        case ToolChoiceTool():
            param = {"type": "tool", "name": choice.name}
        case ToolChoiceNone():
            return {"type": "none"}
    if choice.disable_parallel_tool_use is not None:
        param["disable_parallel_tool_use"] = choice.disable_parallel_tool_use
    return param


def _sdk_thinking(thinking: ThinkingEnabled | ThinkingAdaptive | ThinkingDisabled | None) -> ThinkingConfigParam | Omit:
    match thinking:
        case None:
            return omit
        case ThinkingDisabled():
            return {"type": "disabled"}
        case ThinkingEnabled():
            if thinking.display is None:
                return {"type": "enabled", "budget_tokens": thinking.budget_tokens}
            return {"type": "enabled", "budget_tokens": thinking.budget_tokens, "display": thinking.display}
        case ThinkingAdaptive():
            if thinking.display is None:
                return {"type": "adaptive"}
            return {"type": "adaptive", "display": thinking.display}


def _reply_block(block: ContentBlock, base_url: object) -> ReplyBlock:
    match block.type:
        case "text":
            return ReplyText(text=block.text)
        case "thinking":
            return ReplyThinking(thinking=block.thinking, signature=block.signature)
        case "redacted_thinking":
            return ReplyRedactedThinking(data=block.data)
        case "tool_use":
            return ReplyToolUse(id=block.id, name=block.name, input=dict(block.input))  # type: ignore[arg-type]  # SDK types input as dict[str, object]; it is parsed JSON
        case other:
            raise AnthropicMessagesError(f"{base_url}: the reply has a {other} block, which this package doesn't support")


def _usage(usage: SDKUsage) -> Usage:
    breakdown = usage.cache_creation
    return Usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_creation_input_tokens=usage.cache_creation_input_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        cache_creation_5m_input_tokens=breakdown.ephemeral_5m_input_tokens if breakdown is not None else None,
        cache_creation_1h_input_tokens=breakdown.ephemeral_1h_input_tokens if breakdown is not None else None,
    )
