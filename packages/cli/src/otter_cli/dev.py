"""`otter dev`: tools for working on the workspace itself."""

import sys

import cyclopts

from otter_core.paths import resolve_root
from otter_core.schemas import stale_schemas, write_schemas

app = cyclopts.App(name="dev", help="Tools for working on the otter workspace.")


@app.command
def root() -> None:
    """Print the local root directory (stdout) and where that setting came from (stderr)."""
    resolved = resolve_root()
    print(resolved.path)
    print(f"from: {resolved.source}", file=sys.stderr)


@app.command
def schemas(*, check: bool = False) -> int:
    """Regenerate the JSON Schema snapshots of every package's config models.

    Parameters
    ----------
    check
        Only report stale snapshots, exiting 1 if there are any, instead of writing them.
    """
    if check:
        stale = stale_schemas()
        for path in stale:
            print(f"stale: {path}", file=sys.stderr)
        return 1 if stale else 0
    for path in write_schemas():
        print(f"{'updated' if path.exists() else 'removed'}: {path}")
    return 0
