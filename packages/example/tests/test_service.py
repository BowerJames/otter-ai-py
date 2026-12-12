from otter_example.config import Style
from otter_example.service import greeter


async def test_greet_repeats_and_counts() -> None:
    instance = greeter("otter", Style(punctuation="."))
    assert await instance.greet(times=2) == ["Hello, otter.", "Hello, otter."]
    assert instance.greeted() == 2
