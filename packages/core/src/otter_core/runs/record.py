"""The run record contract: the lines of a run file, `local/runs/<id>.jsonl`.

A run file holds the whole run, one JSON object per line, each with a `kind`:

    run         the run starts: its id, the command line and when
    component   the component, written out in full (nested components inline, no file names)
    action      one per action, in order, written out in full
    built       the component is built
    start       an action starts
    item        one item an action's call yielded (a stream event, a generator's value)
    result      the action's result, when it finished
    error       an exception: from building (action null) or an action; the run stops
    end         the run ends: ok, error or interrupted

The run, component and action lines come before anything is built or called, so a run file
alone says what was done, and can be done again. A file without an `end` line belongs to a run
that is still going, or whose process died.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

__all__ = [
    "ActionFailed",
    "ActionRecord",
    "ActionResult",
    "ActionStarted",
    "ComponentBuilt",
    "ComponentRecord",
    "Item",
    "RunEnded",
    "RunStarted",
]


class _Line(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RunStarted(_Line):
    """The first line of every run file."""

    kind: Literal["run"] = "run"
    id: str = Field(description="The run's id, a UUID; the file is named <id>.jsonl.")
    argv: list[str] = Field(description="The command line, as typed: references stay as given.")
    started_at: datetime = Field(description="When the run started (UTC).")


class ComponentRecord(_Line):
    """The component the run built, written out in full."""

    kind: Literal["component"] = "component"
    component: str = Field(description="The factory that builds it, <package>:<factory>.")
    config: dict[str, JsonValue] = Field(
        description='Its arguments as written; nested components inline as {"!component": {...}}.'
    )


class ActionRecord(_Line):
    """One action of the run, written out in full, in the order they run."""

    kind: Literal["action"] = "action"
    action: int = Field(ge=1, description="1 for the first action.")
    method: str = Field(description="The method called on the built instance.")
    args: dict[str, JsonValue] = Field(description="Its arguments as written.")


class ComponentBuilt(_Line):
    """The component was built; the actions follow."""

    kind: Literal["built"] = "built"
    type: str = Field(description="The built instance's type, e.g. function or ConfigModel.")
    duration_seconds: float = Field(ge=0, description="How long building took.")


class ActionStarted(_Line):
    kind: Literal["start"] = "start"
    action: int = Field(ge=1, description="Which action.")
    at: datetime = Field(description="When it started (UTC).")


class Item(_Line):
    """One item the action's call yielded. `value` is the item as JSON; an item that can't be
    written as JSON is kept as its `repr` instead."""

    kind: Literal["item"] = "item"
    action: int = Field(ge=1, description="Which action.")
    at: datetime = Field(description="When it arrived (UTC).")
    value: JsonValue = Field(default=None, description="The item as JSON.")
    repr: str | None = Field(default=None, description="The item's repr, when it can't be written as JSON.")


class ActionResult(_Line):
    """The action finished: what its call gave (null for a stream)."""

    kind: Literal["result"] = "result"
    action: int = Field(ge=1, description="Which action.")
    value: JsonValue = Field(default=None, description="The result as JSON.")
    repr: str | None = Field(default=None, description="The result's repr, when it can't be written as JSON.")
    items: int = Field(ge=0, description="How many items the call yielded.")
    duration_seconds: float = Field(ge=0, description="How long the action took.")


class ActionFailed(_Line):
    """An exception: the observation that ends the run."""

    kind: Literal["error"] = "error"
    action: int | None = Field(ge=1, description="Which action; null when building failed.")
    type: str = Field(description="The exception's type, e.g. ScriptedModelError.")
    message: str = Field(description="The exception's message.")
    duration_seconds: float = Field(ge=0, description="How long the action (or building) ran before it.")


class RunEnded(_Line):
    """The last line of a run that ended."""

    kind: Literal["end"] = "end"
    status: Literal["ok", "error", "interrupted"] = Field(description="How the run ended.")
    ended_at: datetime = Field(description="When it ended (UTC).")
    duration_seconds: float = Field(ge=0, description="Wall-clock duration of the run.")
    error: str | None = Field(default=None, description="The error message, when status is error.")


RunLine = Annotated[
    RunStarted
    | ComponentRecord
    | ActionRecord
    | ComponentBuilt
    | ActionStarted
    | Item
    | ActionResult
    | ActionFailed
    | RunEnded,
    Field(discriminator="kind"),
]
"""Any line of a run file."""
