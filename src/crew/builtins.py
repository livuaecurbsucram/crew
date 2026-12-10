"""Leaf handlers provided by a default Crew server."""

import asyncio
from typing import Annotated

from pydantic import BaseModel, Field, JsonValue

from crew.registry import ActionRegistry
from crew.scapy_actions import register_scapy_actions


class EchoArgs(BaseModel):
    text: str


async def echo(args: EchoArgs) -> str:
    return args.text


class AddArgs(BaseModel):
    left: int
    right: int


async def add(args: AddArgs) -> int:
    return args.left + args.right


class SleepArgs(BaseModel):
    seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]


async def sleep(args: SleepArgs) -> float:
    await asyncio.sleep(args.seconds)
    return args.seconds


class EqualsArgs(BaseModel):
    left: JsonValue
    right: JsonValue


async def equals(args: EqualsArgs) -> bool:
    return args.left == args.right


def default_registry() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register("echo", "Return the supplied text string verbatim.", EchoArgs, echo)
    registry.register("add", "Add two integers and return their sum.", AddArgs, add)
    registry.register("sleep", "Wait asynchronously for the specified seconds.", SleepArgs, sleep)
    registry.register(
        "equals", "Check whether two JSON values are equal.", EqualsArgs, equals, kind="condition"
    )
    register_scapy_actions(registry)
    return registry
