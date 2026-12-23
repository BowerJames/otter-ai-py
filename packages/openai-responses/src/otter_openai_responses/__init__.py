"""Stream turns from the OpenAI Responses API, statelessly, through the openai SDK."""

from otter_openai_responses.service import openai_responses_streamer

__all__ = ["openai_responses_streamer"]
