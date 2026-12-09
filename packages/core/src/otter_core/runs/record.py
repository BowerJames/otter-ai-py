"""The run record contract: the model behind each run's run.json.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["RunRecord"]


class RunRecord(BaseModel):
    """One command run: written when it starts (status `running`) and again when it ends."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(description="<YYYYMMDD-HHMMSS>-<config name>-<8 random characters>; also the folder name.")
    package: str = Field(description="The package that ran, e.g. chat-completions.")
    command: str = Field(description="The package command that ran, e.g. stream.")
    config: str = Field(description="The config as given on the command line: a name or a path.")
    argv: list[str] = Field(description="The full command line.")
    started_at: datetime = Field(description="When the run started (UTC).")
    ended_at: datetime | None = Field(default=None, description="When the run ended (UTC); null while running.")
    duration_seconds: float | None = Field(default=None, ge=0, description="Wall-clock duration; null while running.")
    status: Literal["running", "ok", "error", "interrupted"] = Field(
        description="running until the run ends; a record left at running means the process died."
    )
    error: str | None = Field(default=None, description="The error message, when status is error.")
    events: int = Field(default=0, ge=0, description="Number of events written to events.jsonl.")
