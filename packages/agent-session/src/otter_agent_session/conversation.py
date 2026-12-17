"""A session's entries: what a session store keeps, and all a session is rebuilt from.

A session is an append-only list of entries, oldest first: one SessionStart, then a MessageEntry
for each message added to the conversation, exactly as the agent's `user_message`,
`assistant_message` or `tool_message` event carried it, and a CustomMessageEntry for each custom
message as it entered (its id, type and content: what the model sees of it is formatted again each
time the session is built). Nothing else is recorded: the model, system message, tools and limits
come from agent_session's arguments each time it is built.
"""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field

from otter_core.config import BaseConfig
from otter_model_stream.conversation import Message

__all__ = ["CustomMessageEntry", "MessageEntry", "SessionEntry", "SessionStart"]


class SessionStart(BaseConfig):
    """The first entry, once: the session exists from here."""

    type: Literal["session"] = "session"
    started: datetime = Field(description="When the session started.")
    version: Literal[1] = Field(default=1, description="The entry format's version.")


class MessageEntry(BaseConfig):
    """A message added to the conversation."""

    type: Literal["message"] = "message"
    message: Message = Field(description="The message, as the event that added it carried it.")


class CustomMessageEntry(BaseConfig):
    """A custom message that entered the conversation."""

    type: Literal["custom_message"] = "custom_message"
    id: str = Field(min_length=1, description="The custom message's id; its tool calls' ids are made from it.")
    custom_type: str = Field(min_length=1, description="Its type: which formatter makes it messages.")
    content: str = Field(description="Its content, as it was added.")


SessionEntry = Annotated[SessionStart | MessageEntry | CustomMessageEntry, Field(discriminator="type")]
