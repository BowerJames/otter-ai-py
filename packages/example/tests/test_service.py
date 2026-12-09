from otter_example.config import GreetConfig
from otter_example.service import greet


async def test_greet_repeats() -> None:
    assert await greet(GreetConfig(name="otter", times=2)) == ["Hello, otter!", "Hello, otter!"]


async def test_greet_defaults_to_once() -> None:
    assert await greet(GreetConfig(name="otter")) == ["Hello, otter!"]
