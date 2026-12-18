"""Exceptions shared by the CLI, the config loader and the server (no heavy imports: `stemview --help` stays fast)."""


class ConfigError(Exception):
    """A configuration problem, reported as one line (file: field: message) instead of a traceback."""
