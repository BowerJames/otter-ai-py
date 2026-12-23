"""An agent-session extension that switches the session's model and keeps the switch in the session,
and the API key lookups it builds models with."""

from otter_model_extension.service import (
    api_key_variable,
    default_providers,
    environment_api_keys,
    given_api_keys,
    model_extension,
)

__all__ = ["api_key_variable", "default_providers", "environment_api_keys", "given_api_keys", "model_extension"]
