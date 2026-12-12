"""Exceptions shared across packages."""


class OtterError(Exception):
    """Base for errors the user can fix (a bad config, a missing file), as opposed to bugs. Its
    message says what was wrong."""


class ConfigError(OtterError, ValueError):
    """A config file could not be read, parsed or validated. The message names the file."""
