"""What agent-session's own entries hold: the data of the three entry types it writes and reads.

A session store keeps entries without knowing what they mean: each is a type and JSON data
(interfaces.py's SessionEntry). agent-session writes three types, and their data is one of these
models' fields: one `session` entry first (SessionStart), then a `message` entry for each message
added to the conversation, exactly as the agent's `user_message`, `assistant_message` or
`tool_message` event carried it (MessageEntry), and a `custom_message` entry for each custom
message as it entered (CustomMessageEntry: its id, type and content; what the model sees of it is
formatted again each time the session is built).

Anything reading a store narrows the entries it knows by type and validates their data with
these models; entries of any other type are someone else's, and are skipped. Nothing else is
recorded by agent-session: the model, system message, tools and limits come from agent_session's
arguments each time it is built.
"""

from datetime import datetime
from typing import Literal

from pydantic import Field

from otter_core.config import BaseConfig
from otter_model_stream.conversation import Message

__all__ = ["CUSTOM_MESSAGE", "MESSAGE", "OWN_TYPES", "SESSION", "CustomMessageEntry", "MessageEntry", "SessionStart"]

SESSION = "session"
"""The type of the entry a session starts with; its data is a SessionStart."""

MESSAGE = "message"
"""The type of a message's entry; its data is a MessageEntry."""

CUSTOM_MESSAGE = "custom_message"
"""The type of a custom message's entry; its data is a CustomMessageEntry."""

OWN_TYPES = (SESSION, MESSAGE, CUSTOM_MESSAGE)
"""The entry types agent-session writes and reads; extensions may not append them."""


class SessionStart(BaseConfig):
    """The data of the first entry, once: the session exists from here."""

    started: datetime = Field(description="When the session started.")
    version: Literal[1] = Field(default=1, description="The entry format's version.")


class MessageEntry(BaseConfig):
    """The data of a message added to the conversation."""

    message: Message = Field(description="The message, as the event that added it carried it.")


class CustomMessageEntry(BaseConfig):
    """The data of a custom message that entered the conversation."""

    id: str = Field(min_length=1, description="The custom message's id; its tool calls' ids are made from it.")
    custom_type: str = Field(min_length=1, description="Its type: which formatter makes it messages.")
    content: str = Field(description="Its content, as it was added.")
