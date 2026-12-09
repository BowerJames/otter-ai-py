"""Exceptions shared across packages. Kept free of heavy imports so the gateway can load it cheaply."""


class OtterError(Exception):
    """Base for errors the user can fix. The gateway prints them as `error: ...` and exits 2."""


class ConfigError(OtterError, ValueError):
    """A config file could not be read, parsed or validated. The message names the file."""


class RootNotConfiguredError(OtterError):
    """No local root directory is configured for this invocation."""


class UsageError(OtterError):
    """A command was given arguments it cannot act on, e.g. a malformed duration."""
