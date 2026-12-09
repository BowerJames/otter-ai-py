"""The `otter` gateway.

Every installed package that declares an `otter.cli` entry point is mounted as
`otter <name>`. Registration is by import path, so a package's code is only imported
when its command is actually run; the one-line help shown by `otter --help` comes from
the package's `description` in its pyproject.toml, which needs no import.
"""

import sys
from collections.abc import Sequence
from importlib.metadata import EntryPoint, entry_points

import cyclopts

from otter_core.env import load_local_env
from otter_core.errors import OtterError
from otter_core.registry import CLI_GROUP

# name -> (import path, help)
BUILTIN_COMMANDS = {
    "dev": ("otter_cli.dev:app", "Tools for working on the otter workspace."),
}


def _summary(ep: EntryPoint) -> str:
    return ep.dist.metadata["Summary"] if ep.dist is not None else ""


def build_app() -> cyclopts.App:
    app = cyclopts.App(name="otter", help="Gateway to the CLIs of every otter package.")
    for name, (import_path, help_text) in BUILTIN_COMMANDS.items():
        app.command(import_path, name=name, help=help_text)
    for ep in sorted(entry_points(group=CLI_GROUP), key=lambda ep: ep.name):
        if ep.name in BUILTIN_COMMANDS:
            raise RuntimeError(f"{CLI_GROUP} entry point {ep.name!r} clashes with a built-in otter command")
        app.command(ep.value, name=ep.name, help=_summary(ep))
    return app


def main(argv: Sequence[str] | None = None) -> None:
    try:
        load_local_env()
        build_app()(sys.argv[1:] if argv is None else list(argv))
    except OtterError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
