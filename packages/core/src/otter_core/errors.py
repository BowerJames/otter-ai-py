"""Exceptions shared across packages. Kept free of heavy imports so the gateway can load it cheaply."""


class ConfigError(ValueError):
    """A config file could not be read, parsed or validated. The message names the file."""
