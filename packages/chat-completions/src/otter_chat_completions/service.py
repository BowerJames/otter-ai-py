"""Stream one chat completion as typed events. Async and CLI-free: it takes the config.

    async with contextlib.aclosing(stream(config)) as events:
        async for event in events:
            ...

`aclosing` guarantees the HTTP stream is closed as soon as the caller stops iterating.
"""

from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack

import openai
from openai import AsyncOpenAI, Omit, omit
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionDeveloperMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionStreamOptionsParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from otter_chat_completions.config import ClientConfig, Message, StreamConfig
from otter_chat_completions.events import Finish, ReasoningDelta, StreamEvent, TextDelta, Usage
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
    """Stream the completion `config` describes: text and reasoning deltas, then one Finish.

    Pass `client` to use a pre-built SDK client (tests do, to replay recorded streams);
    otherwise one is built from `config.client` and closed when the stream ends.
    """
    request = config.request
    finish_reason: str | None = None
    usage: Usage | None = None
    async with AsyncExitStack() as stack:
        if client is None:
            client = await stack.enter_async_context(make_client(config.client))
        try:
            response = await client.chat.completions.create(
                model=request.model,
                messages=[_sdk_message(message) for message in request.messages],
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
                    reasoning = getattr(choice.delta, "reasoning_content", None)
                    if isinstance(reasoning, str) and reasoning:
                        yield ReasoningDelta(text=reasoning)
                    if choice.delta.content:
                        yield TextDelta(text=choice.delta.content)
                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason
        except openai.APIStatusError as exc:
            detail = _provider_message(exc.body) or exc.message
            raise ChatCompletionsError(f"{config.client.base_url}: HTTP {exc.status_code}: {detail}") from exc
        except openai.APIConnectionError as exc:
            raise ChatCompletionsError(f"cannot reach {config.client.base_url}: {exc}") from exc
        except openai.APIError as exc:
            raise ChatCompletionsError(f"{config.client.base_url}: {exc.message}") from exc
    yield Finish(reason=finish_reason, usage=usage)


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


def _sdk_message(message: Message) -> ChatCompletionMessageParam:
    match message.role:
        case "system":
            return ChatCompletionSystemMessageParam(role="system", content=message.content)
        case "developer":
            return ChatCompletionDeveloperMessageParam(role="developer", content=message.content)
        case "user":
            return ChatCompletionUserMessageParam(role="user", content=message.content)
        case "assistant":
            return ChatCompletionAssistantMessageParam(role="assistant", content=message.content)


def _usage(usage: CompletionUsage) -> Usage:
    details = usage.completion_tokens_details
    return Usage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        reasoning_tokens=details.reasoning_tokens if details is not None else None,
    )
