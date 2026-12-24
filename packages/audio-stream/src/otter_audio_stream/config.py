"""What a call is started with, besides its system message: the tools and the conversation so far.

Tools are model-stream's, so one definition serves text and audio models alike.
"""

from typing import Literal

from pydantic import Field

from otter_core.config import BaseConfig
from otter_model_stream.config import Tool

__all__ = ["BYTES_PER_MS", "SAMPLE_RATE", "Said", "Tool"]

SAMPLE_RATE = 24_000
"""Audio is raw 16-bit little-endian mono PCM at this rate, both ways."""

BYTES_PER_MS = SAMPLE_RATE * 2 // 1000


class Said(BaseConfig):
    """Something said earlier, as text."""

    role: Literal["user", "assistant"] = Field(description="Who said it.")
    text: str = Field(min_length=1, description="What was said.")
