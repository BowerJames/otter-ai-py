"""The `otter` gateway.

Two kinds of command:

- `otter <component> run --action <action> ...` builds a component and applies actions to it,
  recording the run (otter_core.runner). The component and each action are references
  (`a:b:c`, files under local/components/ and local/actions/) or paths to files.
- `otter <name> ...` runs a built-in (`dev`) or a package's utility commands: every installed
  package that declares an `otter.cli` entry point is mounted as `otter <name>`. Registration is
  by import path, so a package's code is only imported when its command is run; the help shown
  by `otter --help` is the package's `description`, which needs no import.

A first argument that names a command is that command; anything else is a component.
"""

import sys
from collections.abc import Sequence
from importlib.metadata import EntryPoint, entry_points
from typing import Annotated

import cyclopts

from otter_core.env import load_local_env
from otter_core.errors import OtterError, UsageError
from otter_core.paths import root_dir
from otter_core.registry import CLI_GROUP
from otter_core.runner import run_component
from otter_core.runs.recorder import runs_dir

# name -> (import path, help)
BUILTIN_COMMANDS = {
    "dev": ("otter_cli.dev:app", "Tools for working on the otter workspace."),
}

HELP = """\
Build components, act on them, and record what happens; and the utility commands of every otter package.

    otter COMPONENT run --action ACTION [--action ACTION ...] [--json]

COMPONENT is a reference such as scripted-model:fixed-stream:give-up (the file
local/components/scripted-model/fixed-stream/give-up.yaml) or a path to a component file;
each ACTION likewise, under local/actions/."""

COMPONENT_VERBS = ("run",)


def _summary(ep: EntryPoint) -> str:
    return ep.dist.metadata["Summary"] if ep.dist is not None else ""


def build_app() -> cyclopts.App:
    app = cyclopts.App(name="otter", help=HELP)
    for name, (import_path, help_text) in BUILTIN_COMMANDS.items():
        app.command(import_path, name=name, help=help_text)
    for ep in sorted(entry_points(group=CLI_GROUP), key=lambda ep: ep.name):
        if ep.name in BUILTIN_COMMANDS:
            raise RuntimeError(f"{CLI_GROUP} entry point {ep.name!r} clashes with a built-in otter command")
        app.command(ep.value, name=ep.name, help=_summary(ep))
    return app


def build_component_app(argv: Sequence[str]) -> cyclopts.App:
    """The commands on a component: `otter <component> run ...`."""
    app = cyclopts.App(
        name="otter COMPONENT", help="Commands on a component.", default_parameter=cyclopts.Parameter(negative=())
    )

    @app.command
    async def run(
        component: str,
        /,
        *,
        action: Annotated[list[str] | None, cyclopts.Parameter(name=["--action", "-a"])] = None,
        as_json: Annotated[bool, cyclopts.Parameter(name="--json")] = False,
    ) -> None:
        """Build the component once, apply the actions to it in order, and record the run.

        Parameters
        ----------
        component
            The component: a reference (a:b:c, under local/components/) or a path to its file.
        action
            An action: a reference (a:b, under local/actions/) or a path. Repeat for a sequence.
        as_json
            Print every line of the run file on stdout, instead of each observation.
        """
        await run_component(
            component,
            action or [],
            root=root_dir(),
            runs=runs_dir(),
            argv=argv,
            as_json=as_json,
            out=sys.stdout,
            err=sys.stderr,
        )

    return app


def dispatch(argv: Sequence[str]) -> None:
    """Run the command `argv` asks for (without the program name)."""
    args = list(argv)
    app = build_app()
    if not args or args[0].startswith("-") or args[0] in app:
        app(args)
        return
    component, rest = args[0], args[1:]
    if not rest:
        raise UsageError(f"say what to do with {component}: otter {component} run --action <action>")
    if rest[0] in ("--help", "-h"):
        build_component_app(["otter", *args])(["run", "--help"])
        return
    if rest[0] not in COMPONENT_VERBS:
        raise UsageError(
            f"{args[0]!r} is not an otter command, so it is taken as a component; {rest[0]!r} is not something "
            f"to do with one (try: {', '.join(COMPONENT_VERBS)})"
        )
    build_component_app(["otter", *args])([rest[0], component, *rest[1:]])


def main(argv: Sequence[str] | None = None) -> None:
    try:
        load_local_env()
        dispatch(sys.argv[1:] if argv is None else list(argv))
    except OtterError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
