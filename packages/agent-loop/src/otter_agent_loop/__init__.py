"""Run a model in a loop: stream a turn, run its tool calls, send the results back, until it answers."""

from otter_agent_loop.service import agent

__all__ = ["agent"]
