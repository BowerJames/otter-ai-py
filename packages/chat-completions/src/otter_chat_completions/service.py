"""Stream one chat completion as typed events. Async and CLI-free: it takes the config.

    async with contextlib.aclosing(stream(config)) as events:
        async for event in events:
            ...

`aclosing` guarantees the HTTP stream is closed as soon as the caller stops iterating.
"""

import json
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import cast

import openai
from openai import AsyncOpenAI, Omit, omit
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionDeveloperMessageParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionStreamOptionsParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall
from openai.types.chat.chat_completion_message_function_tool_call_param import Function
from openai.types.shared_params import FunctionDefinition as SDKFunctionDefinition

from otter_chat_completions.config import (
    AssistantMessage,
    ClientConfig,
    DeveloperMessage,
    MessageToolCall,
    StreamConfig,
    SystemMessage,
    Tool,
    ToolMessage,
    UserMessage,
)
from otter_chat_completions.events import (
    Finish,
    Message,
    ReasoningDelta,
    ReplyFunction,
    ReplyMessage,
    ReplyToolCall,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    Usage,
)
from otter_core.errors import OtterError

__all__ = ["ChatCompletionsError", "make_client", "stream"]


class ChatCompletionsError(OtterError):
    """The API rejected the request, failed mid-stream, or could not be reached."""


def make_client(config: ClientConfig) -> AsyncOpenAI:
    """An SDK client for `config`. The API key is unwrapped here and nowhere else."""
    return AsyncOpenAI(
        base_url=str(config.base_url),
        api_key=config.api_key.get_secret_value(),
        timeout=config.timeout,
        max_retries=config.max_retries,
    )


async def stream(config: StreamConfig, *, client: AsyncOpenAI | None = None) -> AsyncGenerator[StreamEvent]:
    """Stream the completion `config` describes.

    Yields text, reasoning and tool-call deltas as they arrive, then one ToolCall per complete
    tool call, then one Message holding the whole turn, then one Finish. Pass `client` to use a pre-built SDK client (tests do, to replay
    recorded streams); otherwise one is built from `config.client` and closed when the stream ends.
    """
    request = config.request
    finish_reason: str | None = None
    usage: Usage | None = None
    calls: dict[int, _PendingCall] = {}
    text: list[str] = []
    reasoning: list[str] = []
    async with AsyncExitStack() as stack:
        if client is None:
            client = await stack.enter_async_context(make_client(config.client))
        try:
            response = await client.chat.completions.create(
                model=request.model,
                messages=[_sdk_message(message) for message in request.messages],
                tools=[_sdk_tool(tool) for tool in request.tools] if request.tools is not None else omit,
                tool_choice=_given(request.tool_choice),
                reasoning_effort=_given(request.reasoning_effort),
                parallel_tool_calls=_given(request.parallel_tool_calls),
                temperature=_given(request.temperature),
                top_p=_given(request.top_p),
                max_tokens=_given(request.max_tokens),
                max_completion_tokens=_given(request.max_completion_tokens),
                stop=_given(request.stop),
                seed=_given(request.seed),
                stream_options=(
                    ChatCompletionStreamOptionsParam(include_usage=request.stream_options.include_usage)
                    if request.stream_options is not None
                    else omit
                ),
                extra_body=request.extra_body or None,
                stream=True,
            )
            async with response:
                async for chunk in response:
                    # Providers report usage either on the finishing chunk (Z.ai) or on a
                    # final chunk with no choices (OpenAI); take it from wherever it appears.
                    if chunk.usage is not None:
                        usage = _usage(chunk.usage)
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    # Non-standard field some providers (e.g. Z.ai) use for streamed reasoning.
                    reasoning_part = getattr(choice.delta, "reasoning_content", None)
                    if isinstance(reasoning_part, str) and reasoning_part:
                        reasoning.append(reasoning_part)
                        yield ReasoningDelta(text=reasoning_part)
                    if choice.delta.content:
                        text.append(choice.delta.content)
                        yield TextDelta(text=choice.delta.content)
                    for fragment in choice.delta.tool_calls or []:
                        yield _record(calls, fragment)
                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason
        except openai.APIStatusError as exc:
            detail = _provider_message(exc.body) or exc.message
            raise ChatCompletionsError(f"{config.client.base_url}: HTTP {exc.status_code}: {detail}") from exc
        except openai.APIConnectionError as exc:
            raise ChatCompletionsError(f"cannot reach {config.client.base_url}: {exc}") from exc
        except openai.APIError as exc:
            raise ChatCompletionsError(f"{config.client.base_url}: {exc.message}") from exc
    completed = [calls[index].complete(index, config.client.base_url) for index in sorted(calls)]
    for call in completed:
        yield call
    yield Message(
        message=ReplyMessage(
            reasoning_content="".join(reasoning) or None,
            content="".join(text) or None,
            tool_calls=[
                ReplyToolCall(id=call.id, function=ReplyFunction(name=call.name, arguments=call.arguments))
                for call in completed
            ]
            or None,
        )
    )
    yield Finish(reason=finish_reason, usage=usage)


@dataclass
class _PendingCall:
    """A tool call being assembled from its streamed fragments."""

    id: str | None = None
    name: str | None = None
    arguments: str = ""

    def complete(self, index: int, base_url: object) -> ToolCall:
        if self.id is None or self.name is None:
            missing = "an id" if self.id is None else "a function name"
            raise ChatCompletionsError(f"{base_url}: tool call {index} arrived without {missing}")
        return ToolCall(index=index, id=self.id, name=self.name, arguments=self.arguments)


def _record(calls: dict[int, _PendingCall], fragment: ChoiceDeltaToolCall) -> ToolCallDelta:
    """Add a streamed fragment to its call and return it as an event."""
    call = calls.setdefault(fragment.index, _PendingCall())
    name = fragment.function.name if fragment.function is not None else None
    arguments = (fragment.function.arguments if fragment.function is not None else None) or ""
    call.id = fragment.id or call.id
    call.name = name or call.name
    call.arguments += arguments
    return ToolCallDelta(index=fragment.index, id=fragment.id or None, name=name or None, arguments=arguments)


def _provider_message(body: object) -> str | None:
    """The provider's own error text from an SDK error body, if it has one.

    The SDK unwraps `{"error": {...}}` into `{"message": ...}`, and keeps a non-JSON body as text.
    """
    if isinstance(body, dict):
        error = body.get("error", body)
        message = error.get("message") if isinstance(error, dict) else None
        return message if isinstance(message, str) and message else None
    return body.strip() or None if isinstance(body, str) else None


def _given[T](value: T | None) -> T | Omit:
    """Unset config fields are left out of the request, rather than sent as null."""
    return omit if value is None else value


def _sdk_message(
    message: SystemMessage | DeveloperMessage | UserMessage | AssistantMessage | ToolMessage,
) -> ChatCompletionMessageParam:
    match message:
        case SystemMessage():
            return ChatCompletionSystemMessageParam(role="system", content=message.content)
        case DeveloperMessage():
            return ChatCompletionDeveloperMessageParam(role="developer", content=message.content)
        case UserMessage():
            return ChatCompletionUserMessageParam(role="user", content=message.content)
        case AssistantMessage():
            param = ChatCompletionAssistantMessageParam(role="assistant")
            if message.content is not None:
                param["content"] = message.content
            if message.tool_calls is not None:
                param["tool_calls"] = [_sdk_tool_call(call) for call in message.tool_calls]
            if message.reasoning_content is None:
                return param
            # Not an SDK field: providers that take reasoning back (e.g. Z.ai) read it from the
            # assistant message. The SDK sends keys it doesn't know as they are.
            return cast(ChatCompletionMessageParam, {**param, "reasoning_content": message.reasoning_content})
        case ToolMessage():
            return ChatCompletionToolMessageParam(
                role="tool", tool_call_id=message.tool_call_id, content=message.content
            )


def _sdk_tool_call(call: MessageToolCall) -> ChatCompletionMessageFunctionToolCallParam:
    """The API takes arguments as JSON text: a mapping is serialized, text is sent unchanged."""
    arguments = call.function.arguments
    return ChatCompletionMessageFunctionToolCallParam(
        id=call.id,
        type="function",
        function=Function(
            name=call.function.name,
            arguments=arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False),
        ),
    )


def _sdk_tool(tool: Tool) -> ChatCompletionFunctionToolParam:
    definition = tool.function
    function = SDKFunctionDefinition(name=definition.name)
    if definition.description is not None:
        function["description"] = definition.description
    if definition.parameters is not None:
        function["parameters"] = dict(definition.parameters)
    if definition.strict is not None:
        function["strict"] = definition.strict
    return ChatCompletionFunctionToolParam(type="function", function=function)


def _usage(usage: CompletionUsage) -> Usage:
    details = usage.completion_tokens_details
    return Usage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        reasoning_tokens=details.reasoning_tokens if details is not None else None,
    )
