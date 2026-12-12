"""The package's logic: factories that build instances, and the instances' methods. CLI-free.

    component: example:greeter        # local/components/<any/path>.yaml
    config:
      name: otter

    method: greet                     # local/actions/<any/path>.yaml
    args: {times: 2}

`uv run otter <component> run --action <action> --action ...` builds the greeter once and calls
the actions on it in order; `greeted` shows what earlier actions did to it.
"""

import asyncio
from typing import Annotated

from pydantic import Field

from otter_core.components import factory
from otter_example.config import Style

__all__ = ["Greeter", "greeter"]


class Greeter:
    """Greets one name, and counts the greetings it has made."""

    def __init__(self, name: str, style: Style) -> None:
        self.name = name
        self.style = style
        self.count = 0

    async def greet(self, times: Annotated[int, Field(ge=1, le=10, description="How many greetings.")] = 1) -> list[str]:
        """Greet `times` times."""
        await asyncio.sleep(0)  # stands in for real async work
        self.count += times
        return [f"{self.style.word}, {self.name}{self.style.punctuation}" for _ in range(times)]

    def greeted(self) -> int:
        """How many greetings this greeter has made so far."""
        return self.count


@factory
def greeter(
    name: Annotated[str, Field(min_length=1, description="Who to greet.")],
    style: Annotated[Style, Field(description="How to greet.")] = Style(),
) -> Greeter:
    """A greeter for one name."""
    return Greeter(name, style)
