"""A persistent agent. Async and CLI-free.

The agent keeps a conversation and runs agent-loop's loop on it, one prompt at a time, in the
background:

    assistant = agent_core(model, definitions, executor, system_message=..., listeners=[listener])
    await assistant.prompt("What is 5 + 6?")      # returns at once; the run goes on
    await assistant.prompt("Now add 10 to that.")  # queued: it runs once the first has finished
    await assistant.wait_for_idle()                # both have run

- `prompt(text)` adds the text to a queue and returns. Each prompt becomes one run of the loop,
  continuing the conversation, after the runs before it.
- `add_custom_message(id, custom_type, content, messages)` adds to the same queue and returns: when
  its turn comes, `messages` (already formatted: agent-core never reads the type or content) join
  the conversation without a model call, and listeners get a CustomMessageEvent. They must stand
  on their own: every tool call answered within them, every tool message answering one of them.
- `is_idle()` is true when nothing is running or queued; `wait_for_idle()` returns once it is.
- `messages()` is the conversation so far: what the agent keeps, then the run in progress's turn
  whose tool calls are still being answered, with the results it has so far. A hook handler sees
  the conversation as it stands at its hook point this way.
- `abort()` stops the run in progress before its next model call (agent-loop's abort event) and
  drops the queued prompts. The run keeps the turns it finished. Queued custom messages are not
  dropped, here or after a failed run or a blocked prompt: they are context, not work.
- A run that raises stops where it is: the agent keeps the user's prompt and every complete turn
  (an assistant message and a result for each of its tool calls), drops an unfinished one, drops
  the queued prompts, logs the exception, and tells listeners with a RunFailed.
- Given a hook bus, the agent emits `before_run` as each queued prompt is about to run; a handler
  may replace the prompt or block it (interfaces.py describes both). A blocked prompt never enters
  the conversation, drops the queued prompts, and listeners get a PromptBlocked. The same bus goes
  to the loop for its own hook points.
- `set_model(model)` replaces the model for every run that starts afterwards, queued prompts'
  runs included; a run in progress keeps the model it started with. It is checked as the model
  given to the factory is, and listeners get a ModelChanged.
- Whenever queued prompts are dropped, listeners get a PromptsDropped naming them and why, straight
  after the event that ended the run (after Done for an abort, or on its own if no run had started).
- Listeners, given to the factory or added with `add_listener` (which returns a function that
  removes it), receive every event of every run, unchanged, in order. A listener that raises is
  logged and skipped; the others, and the agent, carry on.

The agent builds its conversation from the same events listeners see: the `user_message` it emits
as each prompt enters the conversation, and the loop's `assistant_message` and `tool_message`. An idle agent holds no task, so there is nothing to close: to stop, call
`abort()` then `wait_for_idle()`. The model, tool executor and hook bus belong to whoever built
them. The tool definitions are what the model is offered and the executor runs every call it
makes; the agent passes both to the loop as they are, without checking that they agree.

In a scenario:

    components:
      log: !component {factory: scratch.listeners:log_listener, config: {name: log}}
      assistant: !component
        factory: otter_agent_core:agent_core
        config:
          model: !ref model_catalog:model:glm-chat-low
          tool_definitions:
            - name: add
              description: Add two integers.
              parameters: {type: object, properties: {a: {type: integer}, b: {type: integer}}}
          tool_executor: !ref executors:arithmetic
          system_message: Use the add tool for arithmetic.
          listeners: [!id log]
    actions:
      - {target: assistant, call: prompt, args: {text: "What is 5 + 6?"}}
      - {target: assistant, call: wait_for_idle}
"""

import asyncio
import logging
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, JsonValue, ValidationError

from otter_agent_core.events import (
    AgentCoreEvent,
    CustomMessageEvent,
    ModelChanged,
    PromptBlocked,
    PromptsDropped,
    RunFailed,
    UserMessageEvent,
)
from otter_agent_core.interfaces import BEFORE_RUN, BlockPrompt, HookBus, Listener, ReplacePrompt
from otter_agent_loop.config import Limits
from otter_agent_loop.events import ToolMessageEvent
from otter_agent_loop.interfaces import ConversationMessage, Model
from otter_agent_loop.service import run
from otter_core.errors import OtterError
from otter_model_stream.config import check_conversation
from otter_model_stream.conversation import AssistantMessage, ToolMessage, UserMessage
from otter_model_stream.conversation import Message as ConversationItem
from otter_model_stream.events import AssistantMessageEvent
from otter_tools.config import Tool as ToolDefinition
from otter_tools.events import Hook
from otter_tools.interfaces import ToolExecutor

__all__ = ["AgentCore", "AgentCoreError", "agent_core"]

logger = logging.getLogger(__name__)


class AgentCoreError(OtterError):
    """The agent was given something it can't work with."""


@dataclass(frozen=True)
class _Custom:
    """A queued custom message: what enters the conversation, and what listeners are told."""

    event: CustomMessageEvent
    messages: list[ConversationMessage]


class _Subscription:
    """One add_listener: removing it removes exactly this one, even if the listener was added twice."""

    def __init__(self, listener: Listener) -> None:
        self.listener = listener


class AgentCore:
    """A conversation, the loop's parts to continue it, a queue of prompts and the listeners to tell."""

    def __init__(
        self,
        model: Model,
        tool_definitions: Sequence[ToolDefinition],
        tool_executor: ToolExecutor,
        *,
        system_message: str | None = None,
        limits: Limits | None = None,
        hooks: HookBus | None = None,
        messages: Sequence[ConversationMessage] = (),
        listeners: Sequence[Listener] = (),
    ) -> None:
        if not callable(model):
            raise AgentCoreError(f"the model must be callable, not {type(model).__name__}")
        if not callable(tool_executor):
            raise AgentCoreError(f"the tool executor must be callable, not {type(tool_executor).__name__}")
        if hooks is not None and not callable(getattr(hooks, "emit", None)):
            raise AgentCoreError(f"the hooks must be a hook bus with an emit method, not {type(hooks).__name__}")
        for listener in listeners:
            if not callable(listener):
                raise AgentCoreError(f"a listener must be callable, not {type(listener).__name__}")
        _check_start(list(messages))
        self.model = model
        self.tool_definitions = list(tool_definitions)
        self.tool_executor = tool_executor
        self.system_message = system_message
        self.limits = limits or Limits()
        self.hooks = hooks
        self._conversation: list[ConversationMessage] = list(messages)
        self._turn: AssistantMessage | None = None  # the run's reply with tool calls, waiting for their results
        self._results: list[ToolMessage] = []
        self._subscriptions = [_Subscription(listener) for listener in listeners]
        self._queue: deque[str | _Custom] = deque()
        self._aborted: list[str] = []  # prompts abort() dropped, not yet reported
        self._task: asyncio.Task[None] | None = None
        self._abort: asyncio.Event | None = None
        self._idle = asyncio.Event()
        self._idle.set()

    async def prompt(self, text: Annotated[str, Field(description="What the user says.")]) -> None:
        """Queue `text` and return at once: it runs, continuing the conversation, after the
        prompts before it."""
        self._queue.append(text)
        self._start()

    async def set_model(
        self, model: Annotated[Model, Field(description="The model for the runs that start from now on.")]
    ) -> None:
        """Use `model` for every run that starts from now on; a run in progress keeps its model.
        Listeners get a ModelChanged."""
        if not callable(model):
            raise AgentCoreError(f"the model must be callable, not {type(model).__name__}")
        self.model = model
        await self._emit(ModelChanged())

    def add_custom_message(
        self,
        id: Annotated[str, Field(description="The custom message's id.")],
        custom_type: Annotated[str, Field(description="Its type.")],
        content: Annotated[str, Field(description="Its content.")],
        messages: Annotated[
            Sequence[ConversationMessage], Field(description="What the model sees of it; may be empty.")
        ],
    ) -> None:
        """Queue a custom message and return at once: after what is queued before it, `messages`
        join the conversation (no model call) and listeners get a CustomMessageEvent."""
        given = list(messages)
        try:
            check_conversation(given, [])
        except ValueError as exc:
            raise AgentCoreError(f"custom message {id!r}: its messages: {exc}") from exc
        last = given[-1] if given else None
        if isinstance(last, AssistantMessage) and last.tool_calls():
            raise AgentCoreError(f"custom message {id!r}: its messages end with tool calls that have no results")
        event = CustomMessageEvent(id=id, custom_type=custom_type, content=content)
        self._queue.append(_Custom(event=event, messages=given))
        self._start()

    def _start(self) -> None:
        self._idle.clear()
        if self._task is None:
            self._task = asyncio.create_task(self._work())

    def messages(self) -> list[ConversationMessage]:
        """The conversation so far, oldest first: every message kept, then the turn in progress
        (an assistant message whose tool calls are running) and the results it has so far."""
        in_progress: list[ConversationMessage] = [self._turn, *self._results] if self._turn is not None else []
        return [*self._conversation, *in_progress]

    def is_idle(self) -> bool:
        """True when nothing is running and nothing is queued."""
        return self._task is None

    async def wait_for_idle(self) -> None:
        """Return once nothing is running and nothing is queued."""
        await self._idle.wait()

    def abort(self) -> None:
        """Stop the run in progress before its next model call, and drop the queued prompts.
        Prompts sent afterwards run as usual. Does nothing when idle."""
        self._aborted.extend(self._prompts())  # reported by the worker, once the run in progress has ended
        self._keep_custom()
        if self._abort is not None:
            self._abort.set()

    def add_listener(self, listener: Listener) -> Callable[[], None]:
        """Send `listener` every event from now on. Returns a function that stops it (safe to call twice)."""
        subscription = _Subscription(listener)
        self._subscriptions.append(subscription)

        def unsubscribe() -> None:
            if subscription in self._subscriptions:
                self._subscriptions.remove(subscription)

        return unsubscribe

    async def _work(self) -> None:
        try:
            while True:
                if self._aborted:
                    dropped, self._aborted = self._aborted, []
                    await self._emit(PromptsDropped(reason="aborted", prompts=dropped))
                if not self._queue:
                    break
                item = self._queue.popleft()
                if isinstance(item, _Custom):
                    self._conversation.extend(item.messages)
                    await self._emit(item.event)
                    continue
                self._abort = asyncio.Event()
                await self._run(item, self._abort)
                self._abort = None
        finally:
            self._task = None
            self._abort = None
            self._idle.set()

    async def _run(self, text: str, abort: asyncio.Event) -> None:
        try:
            decision = await self._before_run(text)
            if isinstance(decision, BlockPrompt) and decision.block:
                await self._emit(PromptBlocked(prompt=text, reason=decision.reason or ""))
                await self._drop_queue("blocked")
                return
            sent = decision.prompt if isinstance(decision, ReplacePrompt) else text
            message = UserMessage(role="user", content=sent)
            self._conversation.append(message)
            await self._emit(UserMessageEvent(message=message, prompt=text))
            async with aclosing(
                run(
                    self.model,
                    tool_definitions=self.tool_definitions,
                    tool_executor=self.tool_executor,
                    system_message=self.system_message,
                    messages=list(self._conversation),
                    limits=self.limits,
                    hooks=self.hooks,
                    abort=abort,
                )
            ) as events:
                async for event in events:
                    if isinstance(event, AssistantMessageEvent) and event.message is not None:
                        reply = event.message
                        if reply.tool_calls():
                            self._turn, self._results = reply, []
                        else:
                            self._conversation.append(reply)
                    elif isinstance(event, ToolMessageEvent) and self._turn is not None:
                        self._results.append(event.message)
                        if len(self._results) == len(self._turn.tool_calls()):  # the turn is complete: keep it
                            self._conversation.extend([self._turn, *self._results])
                            self._turn, self._results = None, []
                    await self._emit(event)
        except Exception as exc:
            logger.exception("the run for prompt %r failed", text)
            await self._emit(RunFailed(prompt=text, error_type=type(exc).__name__, message=str(exc)))
            await self._drop_queue("failed")
        finally:
            self._turn, self._results = None, []  # an unfinished turn is dropped

    async def _drop_queue(self, reason: Literal["failed", "blocked"]) -> None:
        """Drop the queued prompts (not custom messages), and tell listeners if there were any."""
        if dropped := self._prompts():
            self._keep_custom()
            await self._emit(PromptsDropped(reason=reason, prompts=dropped))

    def _prompts(self) -> list[str]:
        return [item for item in self._queue if isinstance(item, str)]

    def _keep_custom(self) -> None:
        """Drop the queued prompts, keeping the custom messages in order."""
        self._queue = deque(item for item in self._queue if isinstance(item, _Custom))

    async def _before_run(self, text: str) -> BlockPrompt | ReplacePrompt | None:
        """Emit before_run, tell listeners, and read the decision: None to run `text` as it is."""
        if self.hooks is None:
            return None
        payload: dict[str, JsonValue] = {"prompt": text, "queued": len(self._prompts())}
        decision = await self.hooks.emit(BEFORE_RUN, payload)
        await self._emit(Hook(hook=BEFORE_RUN, payload=payload, decision=decision))
        if decision is None:
            return None
        shape: type[BlockPrompt] | type[ReplacePrompt] = BlockPrompt if "block" in decision else ReplacePrompt
        try:
            return shape.model_validate(decision)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'decision'}: {e['msg']}" for e in exc.errors())
            raise AgentCoreError(
                f"a {BEFORE_RUN} decision must be a BlockPrompt, a ReplacePrompt or null: {problems}"
            ) from None

    async def _emit(self, event: AgentCoreEvent) -> None:
        for subscription in list(self._subscriptions):
            try:
                await subscription.listener(event)
            except Exception:
                logger.exception("listener %r failed on a %s event", subscription.listener, event.type)


def _check_start(messages: list[ConversationMessage]) -> None:
    try:
        check_conversation(messages, [])
    except ValueError as exc:
        raise AgentCoreError(f"the starting conversation: {exc}") from exc
    last = messages[-1] if messages else None
    if isinstance(last, AssistantMessage) and last.tool_calls():
        raise AgentCoreError("the starting conversation ends with tool calls that have no results")


def agent_core(
    model: Annotated[Model, Field(description="A model component: anything that streams a turn when called.")],
    tool_definitions: Annotated[
        list[ToolDefinition], Field(description="The tools the model is offered; may be empty.")
    ],
    tool_executor: Annotated[
        ToolExecutor,
        Field(description="A tool executor component: runs every tool call the model makes, whatever its name."),
    ],
    system_message: Annotated[
        str | None,
        Field(description="Instructions for the model, sent as given, even empty; None sends none."),
    ] = None,
    limits: Annotated[Limits, Field(description="What each run may use before it stops.")] = Limits(),
    hooks: Annotated[
        HookBus | None,
        Field(
            description="A hook bus component: the agent's before_run, and the loop's before_tool_call and tool_result."
        ),
    ] = None,
    messages: Annotated[
        list[ConversationItem], Field(description="The conversation to start from, oldest first; empty by default.")
    ] = [],  # noqa: B006  # validated into a fresh list for each component
    listeners: Annotated[
        list[Listener], Field(description="Listener components: each receives every event, as it happens.")
    ] = [],  # noqa: B006  # validated into a fresh list for each component
) -> AgentCore:
    """A persistent agent: it keeps its conversation and runs each prompt in the background."""
    return AgentCore(
        model,
        tool_definitions,
        tool_executor,
        system_message=system_message,
        limits=limits,
        hooks=hooks,
        messages=messages,
        listeners=listeners,
    )
