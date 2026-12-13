"""Run a model in a loop: stream a turn, run its tool calls, send the results back, until it answers.

The package ships no factory: `otter_agent_loop.service.run` is the loop, and otter-agent-core's
persistent agent is what components build.
"""

__all__: list[str] = []
