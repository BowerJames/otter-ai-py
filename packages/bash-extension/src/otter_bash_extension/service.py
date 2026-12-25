"""An agent-session extension that gives the model a `bash` tool.

    session = await agent_session(model, store, [bash_extension(Path("."))])

Each call runs `bash -c <command>` as a process of its own, started in `cwd`, so nothing carries
from one call to the next: a `cd` or `export` lasts for its call only (chain with `&&`). The call
returns once bash exits; anything the command left running in the background is then killed, so
every process a call starts ends with it.

- Timeout: the model may give `timeout` (seconds) on a call, longer or shorter; a call that
  doesn't gets the extension's `timeout`. A command still running then is killed, with every
  process it started (it runs in a process group of its own), and the call is an error that says
  so, with what it printed until then. A call cancelled from outside (agent-loop's tool_timeout,
  or the session aborting) kills them too, rather than leave them running.
- Output: stdout and stderr together, as the model would see them in a terminal, decoded as UTF-8
  (bytes that aren't, as U+FFFD). At most `max_output` characters reach the model: past that, the
  first and last halves are kept with a note of how many characters were cut between them. It is
  read as it comes, keeping only those halves, so memory stays bounded however much is printed.
- Result: the output, then the exit code (or the signal that killed bash). A non-zero exit is a
  result, not an error: the model needs to see a failing test. A call is an error (is_error) only
  when it timed out or bash couldn't start, or its arguments don't fit. `details` keeps the exit
  code, duration, whether it timed out and how many characters were cut.
- Environment: commands get a minimal environment (PATH, HOME, LANG, TERM, as the process has
  them), so the agent's own variables, its API keys among them, are out of reach; `env` is laid
  over it, adding variables or replacing them. `inherit_env=True` starts from the process's whole
  environment instead, `env` still laid over it.
- Logging: each call's command, exit code and duration at INFO; never its output.

This is not a sandbox: commands run as the agent's user, with its access to the filesystem and
network; `cwd` is only where they start. Approval belongs outside the tool: a `before_tool_call`
hook handler (registered by another extension) can block a `bash` call before it runs.

In a scenario:

    extensions:
      - !component
        factory: otter_bash_extension:bash_extension
        config: {cwd: /path/to/project, timeout: 60, env: {CI: "1"}}
"""

import asyncio
import codecs
import json
import logging
import os
import signal
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, JsonValue, ValidationError

from otter_agent_session.interfaces import Extension, ExtensionContext, RunContext
from otter_bash_extension.config import BashCall
from otter_core.errors import OtterError
from otter_tools.config import Tool as ToolDefinition
from otter_tools.interfaces import ToolOutput

__all__ = ["BashExtensionError", "BashTool", "bash_extension"]

logger = logging.getLogger(__name__)

MINIMAL_ENV = ("PATH", "HOME", "LANG", "TERM")
"""The variables a command gets from the process by default."""

READ_CHUNK = 65_536
DRAIN_TIMEOUT = 5.0
"""Seconds to wait for the output's end once every process is gone (it comes at once)."""
EXIT_POLL = 0.02
"""Seconds between checks for bash's exit. asyncio's `process.wait()` returns only once the output
pipe closes, which a background process holding it would delay; `returncode` is set at exit."""


class BashExtensionError(OtterError):
    """The bash extension can't be made as asked."""


class _Capture:
    """Output as it comes, decoded, keeping only its head and tail: `limit` characters in all."""

    def __init__(self, limit: int) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._head_limit = (limit + 1) // 2
        self._tail_limit = limit // 2
        self._head = ""
        self._tail = ""
        self.cut = 0

    def feed(self, data: bytes, final: bool = False) -> None:
        text = self._decoder.decode(data, final=final)
        room = self._head_limit - len(self._head)
        if room > 0:
            self._head += text[:room]
            text = text[room:]
        if not text:
            return
        self._tail += text
        over = len(self._tail) - self._tail_limit
        if over > 0:
            self.cut += over
            self._tail = self._tail[over:]

    def text(self) -> str:
        if not self.cut:
            return self._head + self._tail
        return f"{self._head}\n[... {self.cut:,} characters cut ...]\n{self._tail}"


def _kill(group: int) -> None:
    """Kill every process left in the group; none left is fine."""
    try:
        os.killpg(group, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _seconds(seconds: float) -> str:
    return f"{seconds:g} second" + ("" if seconds == 1 else "s")


def _ended(code: int | None) -> str:
    if code is None:
        return "still running"
    return f"exit code {code}" if code >= 0 else f"killed by signal {-code}"


class BashTool:
    """The `bash` tool: runs one command per call."""

    def __init__(self, cwd: Path, timeout: float, max_output: int, env: Mapping[str, str]) -> None:
        self.cwd = cwd
        self.timeout = timeout
        self.max_output = max_output
        self.env = dict(env)

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="bash",
            description=(
                "Run a command with bash -c, in the working directory, and get its output (stdout and stderr "
                "together) and exit code. Each call is a new process: cd and export don't carry to the next "
                "call, so chain commands with &&. Processes left running in the background are killed when the "
                f"command ends. Long output keeps its first and last {self.max_output // 2:,} characters. "
                f"A command running longer than its timeout ({_seconds(self.timeout)} unless the call gives "
                "timeout) is killed."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The command to run."},
                    "timeout": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": f"Seconds before the command is killed; default {self.timeout:g}.",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        )

    async def __call__(self, context: RunContext, arguments: dict[str, JsonValue] | str, /) -> ToolOutput:
        try:
            parsed: Any = json.loads(arguments) if isinstance(arguments, str) else arguments
        except json.JSONDecodeError as exc:
            return ToolOutput(output=f"the arguments aren't JSON: {exc}", is_error=True)
        try:
            call = BashCall.model_validate(parsed)
        except ValidationError as exc:
            error = exc.errors()[0]
            where = ".".join(str(part) for part in error["loc"])
            problem = f"{where}: {error['msg']}" if where else error["msg"]
            return ToolOutput(output=f"the arguments don't fit: {problem}", is_error=True)
        return await self.run(call.command, call.timeout if call.timeout is not None else self.timeout)

    async def run(self, command: str, timeout: float) -> ToolOutput:
        """Run `command`, killing it and everything it started after `timeout` seconds."""
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            process = await asyncio.create_subprocess_exec(
                "bash",
                "-c",
                command,
                cwd=self.cwd,
                env=self.env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            logger.info("bash: couldn't start %r: %s", command, exc)
            return ToolOutput(output=f"bash couldn't start: {exc}", is_error=True)

        group = process.pid  # start_new_session: bash leads a process group of its own
        capture = _Capture(self.max_output)
        stdout = process.stdout
        assert stdout is not None  # stdout=PIPE

        async def read() -> None:
            while data := await stdout.read(READ_CHUNK):
                capture.feed(data)
            capture.feed(b"", final=True)

        async def exited() -> None:
            while process.returncode is None:
                await asyncio.sleep(EXIT_POLL)

        reader = asyncio.create_task(read())
        timed_out = False
        try:
            try:
                await asyncio.wait_for(exited(), timeout)
            except TimeoutError:
                timed_out = True
            _kill(group)  # what the command left running, or all of it on a timeout
            try:
                await asyncio.wait_for(asyncio.shield(reader), DRAIN_TIMEOUT)
            except TimeoutError:
                reader.cancel()
            await asyncio.wait_for(process.wait(), DRAIN_TIMEOUT)
        except asyncio.CancelledError:
            _kill(group)
            reader.cancel()
            logger.info("bash: %r cancelled after %.2fs; killed", command, loop.time() - started)
            raise

        duration = loop.time() - started
        code = process.returncode
        output = capture.text() or "(no output)"
        details: dict[str, JsonValue] = {
            "exit_code": code,
            "duration": round(duration, 3),
            "timed_out": timed_out,
            "cut": capture.cut,
        }
        if timed_out:
            logger.info("bash: %r timed out after %gs; killed", command, timeout)
            return ToolOutput(
                output=f"{output}\n[timed out after {_seconds(timeout)}; the command was killed]",
                is_error=True,
                details=details,
            )
        logger.info("bash: %r ended with %s after %.2fs", command, _ended(code), duration)
        return ToolOutput(output=f"{output}\n[{_ended(code)}]", details=details)


def _environment(env: Mapping[str, str], inherit_env: bool) -> dict[str, str]:
    if inherit_env:
        base = dict(os.environ)
    else:
        base = {name: os.environ[name] for name in MINIMAL_ENV if name in os.environ}
        base.setdefault("PATH", os.defpath)
    return {**base, **env}


def bash_extension(
    cwd: Annotated[Path, Field(description="The directory commands start in; it must exist.")],
    timeout: Annotated[
        float, Field(gt=0, description="Seconds before a command is killed, unless its call gives its own.")
    ] = 120,
    max_output: Annotated[
        int, Field(gt=0, description="Characters of output the model sees: past that, the head and tail are kept.")
    ] = 30_000,
    env: Annotated[
        dict[str, str], Field(description="Variables laid over the commands' environment: added or replacing.")
    ] = {},  # noqa: B006  # never changed
    inherit_env: Annotated[
        bool,
        Field(description="Start from the process's whole environment, API keys included, instead of PATH, HOME, "
              "LANG and TERM."),
    ] = False,
) -> Extension:
    """An extension that registers the `bash` tool."""
    directory = Path(cwd)
    if not directory.is_dir():
        raise BashExtensionError(f"cwd must be an existing directory: {directory} isn't")
    if not timeout > 0:
        raise BashExtensionError(f"timeout must be above 0 seconds, not {timeout}")
    if not max_output > 0:
        raise BashExtensionError(f"max_output must be above 0 characters, not {max_output}")
    for name, value in env.items():
        given: object = value  # the runtime guard: env is text
        if not isinstance(given, str):
            raise BashExtensionError(f"env must map names to text: {name!r} is {type(given).__name__}")
    root = directory.resolve()
    passed = dict(env)

    async def bash_extension(api: ExtensionContext) -> None:
        # a tool per session, its environment read as the session is built: nothing kept on the extension
        api.register_tool(BashTool(root, float(timeout), max_output, _environment(passed, inherit_env)))

    return bash_extension
