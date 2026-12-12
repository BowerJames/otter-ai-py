"""The package's input contract: the settings its factories share.

The factories in service.py take their settings as parameters (their signatures are the schemas
of the component files that use them); this module holds the types they share.
"""

from typing import Literal

__all__: list[str] = []

AfterLast = Literal["error", "repeat", "cycle"]
"""What a scripted stream does when called after its last stream."""
