"""The package's logic: async functions that take configs and know nothing about the CLI."""

import asyncio

from otter_example.config import GreetConfig


async def greet(config: GreetConfig) -> list[str]:
    await asyncio.sleep(0)  # stands in for real async work
    return [f"Hello, {config.name}!" for _ in range(config.times)]
