#!/usr/bin/env python3
"""Claude Code PreToolUse hook for Bash: refuse any command that names a .env file.

Secret values live in local/.env and must never enter an agent's conversation. Read deny
rules in .claude/settings.json cover the file tools; this covers the shell, where a file
can be read in too many ways to list (cat, head, source, python -c, ...).

Matches `.env` and `.env.<anything>` as a file name, not `.envrc`, `foo.env` or `--env-file`.
Fails closed: a payload it cannot parse is refused too.
"""

import json
import re
import sys

DOTENV = re.compile(r"(^|[^A-Za-z0-9_-])\.env([^A-Za-z0-9_]|$)")
REASON = (
    "Blocked: this command names a .env file. Secrets live there and must never enter the "
    "conversation. Ask the user to edit local/.env themselves."
)


def deny(reason: str) -> None:
    decision = {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason}
    json.dump({"hookSpecificOutput": decision}, sys.stdout)


def main() -> None:
    try:
        command = json.load(sys.stdin).get("tool_input", {}).get("command", "")
    except (json.JSONDecodeError, AttributeError):
        deny("Blocked: the .env guard hook could not read this command.")
        return
    if isinstance(command, str) and DOTENV.search(command):
        deny(REASON)


if __name__ == "__main__":
    main()
