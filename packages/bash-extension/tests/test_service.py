import asyncio
import json
import logging
from pathlib import Path
from typing import Any, cast

import pytest

from otter_agent_loop.interfaces import ToolOutput
from otter_agent_session.interfaces import ExtensionContext, RunContext
from otter_bash_extension.service import BashExtensionError, BashTool, bash_extension

NO_CONTEXT = cast(RunContext, None)  # the tool doesn't use its run context


class Api:
    """Keeps the tools an extension registers."""

    def __init__(self) -> None:
        self.tools: list[Any] = []

    def register_tool(self, tool: Any) -> None:
        self.tools.append(tool)


async def tool_in(cwd: Path, **settings: Any) -> BashTool:
    api = Api()
    await bash_extension(cwd, **settings)(cast(ExtensionContext, api))
    [tool] = api.tools
    assert isinstance(tool, BashTool)
    return tool


async def run(cwd: Path, arguments: dict[str, Any] | str, **settings: Any) -> ToolOutput:
    tool = await tool_in(cwd, **settings)
    return await tool(NO_CONTEXT, arguments)


# --- what a call returns ----------------------------------------------------------------------


async def test_a_call_returns_the_output_and_exit_code(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("remember the milk\n")
    result = await run(tmp_path, {"command": "ls && cat notes.txt"})
    assert result.output == "notes.txt\nremember the milk\n\n[exit code 0]"
    assert not result.is_error
    assert result.details is not None and result.details["exit_code"] == 0 and result.details["timed_out"] is False


async def test_a_failing_command_is_a_result_not_an_error(tmp_path: Path) -> None:
    result = await run(tmp_path, {"command": "echo out; echo err >&2; exit 3"})
    assert result.output == "out\nerr\n\n[exit code 3]"  # stderr with stdout, in order
    assert not result.is_error


async def test_no_output_says_so(tmp_path: Path) -> None:
    assert (await run(tmp_path, {"command": "true"})).output == "(no output)\n[exit code 0]"


async def test_arguments_may_come_as_json_text(tmp_path: Path) -> None:
    result = await run(tmp_path, json.dumps({"command": "echo hi"}))
    assert result.output == "hi\n\n[exit code 0]"


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [
        ("{not json", "the arguments aren't JSON: "),
        ({}, "the arguments don't fit: command: Field required"),
        ({"command": ""}, "the arguments don't fit: command: String should have at least 1 character"),
        ({"command": "true", "timeout": 0}, "the arguments don't fit: timeout: Input should be greater than 0"),
        ({"command": "true", "shell": "zsh"}, "the arguments don't fit: shell: Extra inputs are not permitted"),
    ],
)
async def test_arguments_that_don_t_fit_are_an_error_for_the_model(
    tmp_path: Path, arguments: dict[str, Any] | str, problem: str
) -> None:
    result = await run(tmp_path, arguments)
    assert result.is_error
    assert result.output.startswith(problem)


# --- where and how commands run ---------------------------------------------------------------


async def test_each_call_starts_in_cwd_and_nothing_carries_over(tmp_path: Path) -> None:
    tool = await tool_in(tmp_path)
    first = await tool(NO_CONTEXT, {"command": "mkdir sub && cd sub && export MARK=1 && pwd"})
    second = await tool(NO_CONTEXT, {"command": "pwd; echo mark=${MARK:-unset}"})
    assert first.output == f"{tmp_path.resolve()}/sub\n\n[exit code 0]"
    assert second.output == f"{tmp_path.resolve()}\nmark=unset\n\n[exit code 0]"


async def test_commands_get_no_input(tmp_path: Path) -> None:
    result = await run(tmp_path, {"command": "cat; echo read"}, timeout=5)
    assert result.output == "read\n\n[exit code 0]"  # stdin is empty: cat ends at once


# --- timeouts and killing ---------------------------------------------------------------------


async def test_the_default_timeout_kills_the_command(tmp_path: Path) -> None:
    result = await run(tmp_path, {"command": "echo started; sleep 3 && touch late.txt"}, timeout=0.5)
    assert result.is_error
    assert result.output == "started\n\n[timed out after 0.5 seconds; the command was killed]"
    assert result.details is not None and result.details["timed_out"] is True
    await asyncio.sleep(3)
    assert not (tmp_path / "late.txt").exists()


async def test_a_call_may_lower_or_raise_the_timeout(tmp_path: Path) -> None:
    lowered = await run(tmp_path, {"command": "sleep 3", "timeout": 0.5}, timeout=30)
    assert lowered.is_error and "timed out after 0.5 seconds" in lowered.output

    one = await run(tmp_path, {"command": "sleep 3", "timeout": 1}, timeout=30)
    assert one.output.endswith("[timed out after 1 second; the command was killed]")

    raised = await run(tmp_path, {"command": "sleep 1 && echo ok", "timeout": 5}, timeout=0.5)
    assert raised.output == "ok\n\n[exit code 0]"


async def test_a_timeout_kills_every_process_the_command_started(tmp_path: Path) -> None:
    result = await run(
        tmp_path, {"command": "(sleep 2 && touch child.txt) & sleep 2 && touch parent.txt"}, timeout=0.5
    )
    assert result.is_error
    await asyncio.sleep(2.5)
    assert sorted(path.name for path in tmp_path.iterdir()) == []


async def test_what_a_finished_command_left_running_is_killed(tmp_path: Path) -> None:
    result = await run(tmp_path, {"command": "(sleep 1 && touch orphan.txt) & echo done"}, timeout=10)
    assert result.output == "done\n\n[exit code 0]"
    await asyncio.sleep(1.5)
    assert not (tmp_path / "orphan.txt").exists()


async def test_a_cancelled_call_kills_the_command(tmp_path: Path) -> None:
    tool = await tool_in(tmp_path, timeout=30)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(tool(NO_CONTEXT, {"command": "sleep 2 && touch late.txt"}), 0.5)
    await asyncio.sleep(2.5)
    assert not (tmp_path / "late.txt").exists()


# --- output -----------------------------------------------------------------------------------


async def test_long_output_keeps_its_head_and_tail(tmp_path: Path) -> None:
    result = await run(tmp_path, {"command": "seq 1 1000"}, max_output=20)
    printed = "".join(f"{n}\n" for n in range(1, 1001))
    assert result.output == f"{printed[:10]}\n[... {len(printed) - 20:,} characters cut ...]\n{printed[-10:]}\n[exit code 0]"
    assert result.details is not None and result.details["cut"] == len(printed) - 20


async def test_the_cut_counts_characters_and_never_splits_one(tmp_path: Path) -> None:
    text = "日本語のテキスト" * 50  # 3 bytes a character in UTF-8
    result = await run(tmp_path, {"command": f"printf '%s' '{text}'"}, max_output=9)
    head, rest = result.output.split("\n[... ", 1)
    cut, tail = rest.split(" characters cut ...]\n", 1)
    assert head == text[:5]
    assert tail == text[-4:] + "\n[exit code 0]"
    assert int(cut.replace(",", "")) == len(text) - 9
    assert "�" not in result.output


async def test_large_output_is_read_without_keeping_it(tmp_path: Path) -> None:
    result = await run(tmp_path, {"command": "head -c 50000000 /dev/zero | tr '\\0' 'x'"}, max_output=10)
    assert result.output == "xxxxx\n[... 49,999,990 characters cut ...]\nxxxxx\n[exit code 0]"


async def test_bytes_that_aren_t_utf_8_are_replaced(tmp_path: Path) -> None:
    result = await run(tmp_path, {"command": "printf 'a\\377b'"})
    assert result.output == "a�b\n[exit code 0]"


# --- environment ------------------------------------------------------------------------------


def variables(output: str) -> dict[str, str]:
    lines = output.rsplit("\n[exit code", 1)[0].splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line)


async def test_commands_get_a_minimal_environment_with_env_laid_over_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZAI_CODING_PLAN_API_KEY", "stand-in-key")
    monkeypatch.setenv("LANG", "en_GB.UTF-8")
    result = await run(tmp_path, {"command": "env"}, env={"GREETING": "hi", "LANG": "C"})
    seen = variables(result.output)
    assert "ZAI_CODING_PLAN_API_KEY" not in seen
    assert "stand-in-key" not in result.output
    assert seen["GREETING"] == "hi" and seen["LANG"] == "C"
    assert "PATH" in seen and "HOME" in seen


async def test_inherit_env_passes_the_whole_environment_with_env_laid_over_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZAI_CODING_PLAN_API_KEY", "stand-in-key")
    monkeypatch.setenv("LANG", "en_GB.UTF-8")
    result = await run(tmp_path, {"command": "env"}, env={"GREETING": "hi", "LANG": "C"}, inherit_env=True)
    seen = variables(result.output)
    assert seen["ZAI_CODING_PLAN_API_KEY"] == "stand-in-key"
    assert seen["GREETING"] == "hi" and seen["LANG"] == "C"


async def test_the_environment_is_read_as_each_session_is_built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    extension = bash_extension(tmp_path)
    first, second = Api(), Api()
    monkeypatch.setenv("LANG", "first")
    await extension(cast(ExtensionContext, first))
    monkeypatch.setenv("LANG", "second")
    await extension(cast(ExtensionContext, second))
    assert first.tools[0] is not second.tools[0]  # a tool per session
    assert first.tools[0].env["LANG"] == "first" and second.tools[0].env["LANG"] == "second"


# --- the tool, logs and the factory -----------------------------------------------------------


async def test_the_definition_tells_the_model_how_calls_work(tmp_path: Path) -> None:
    definition = (await tool_in(tmp_path, timeout=60)).definition
    assert definition.name == "bash"
    assert definition.parameters is not None and definition.parameters["required"] == ["command"]
    assert definition.description is not None and "(60 seconds unless" in definition.description
    one = (await tool_in(tmp_path, timeout=1)).definition.description
    assert one is not None and "(1 second unless" in one


async def test_logs_name_the_command_and_how_it_ended_never_the_output(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="otter_bash_extension"):
        await run(tmp_path, {"command": "echo secret-output; exit 1"})
    [message] = caplog.messages
    assert message.startswith("bash: 'echo secret-output; exit 1' ended with exit code 1 after ")
    assert "secret-output\n" not in caplog.text


def test_what_the_extension_can_t_be_made_with(tmp_path: Path) -> None:
    with pytest.raises(BashExtensionError, match="^cwd must be an existing directory: .*missing isn't$"):
        bash_extension(tmp_path / "missing")
    (tmp_path / "file").write_text("")
    with pytest.raises(BashExtensionError, match="isn't$"):
        bash_extension(tmp_path / "file")
    with pytest.raises(BashExtensionError, match="^timeout must be above 0 seconds, not 0$"):
        bash_extension(tmp_path, timeout=0)
    with pytest.raises(BashExtensionError, match="^max_output must be above 0 characters, not -1$"):
        bash_extension(tmp_path, max_output=-1)
    with pytest.raises(BashExtensionError, match="^env must map names to text: 'CI' is int$"):
        bash_extension(tmp_path, env={"CI": 1})  # type: ignore[dict-item]  # the runtime guard
