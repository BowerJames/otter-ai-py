"""The neutral events, as run files and stores see them."""

import json

from otter_audio_stream.events import Audio, Closed, Usage


def test_audio_is_bytes_and_base64_in_json() -> None:
    event = Audio(data=b"\x00\xff\xfe\x01")
    assert event.model_dump()["data"] == b"\x00\xff\xfe\x01"
    assert json.loads(event.model_dump_json()) == {"type": "audio", "data": "AP/+AQ=="}


def test_usage_says_what_its_api_counts() -> None:
    event = Closed(reason="requested", usage=Usage(seconds=12))
    assert event.model_dump(exclude_none=True) == {"type": "closed", "reason": "requested", "usage": {"seconds": 12}}
