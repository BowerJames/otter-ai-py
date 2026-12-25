"""A persistent agent whose conversation lives in a session store, and is rebuilt from it exactly."""

from otter_chat_session.service import chat_session, with_extensions

__all__ = ["chat_session", "with_extensions"]
