import argparse
import asyncio
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="otter")
    parser.add_argument("--name", default="world", help="who to greet")
    return parser


async def greet(name: str) -> str:
    await asyncio.sleep(0)
    return f"Hello, {name}!"


async def run(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(await greet(args.name))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(run(argv))
