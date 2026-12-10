"""Named FIFO channels and their behavior tree actions."""

import asyncio
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, TypeAdapter

from crew.registry import ActionRegistry
from crew.storage import ChannelMessage as ChannelMessage
from crew.storage import Storage

type ChannelName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z][a-zA-Z0-9_.-]{0,127}$")]
type ReceiveSeconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]

DEFAULT_RECEIVE_SECONDS = 30.0
_CHANNEL_NAME = TypeAdapter(ChannelName)
_RECEIVE_SECONDS = TypeAdapter(ReceiveSeconds)
_MESSAGE_VALUE = TypeAdapter(JsonValue, config=ConfigDict(allow_inf_nan=False))


class Channels:
    """Coordinate channel readers and writers within one server lifecycle."""

    def __init__(self, storage: Storage) -> None:
        self._storage = storage
        self._waiters: dict[str, set[asyncio.Event]] = {}

    async def send(self, channel: str, value: JsonValue) -> ChannelMessage:
        channel = _CHANNEL_NAME.validate_python(channel, strict=True)
        value = _MESSAGE_VALUE.validate_python(value, strict=True)

        async def publish() -> ChannelMessage:
            message = await self._storage.enqueue_channel(channel, value)
            for waiter in self._waiters.get(channel, ()):
                waiter.set()
            return message

        # A cancelled sender must finish signalling readers if the write commits.
        publication = asyncio.create_task(publish())
        try:
            return await asyncio.shield(publication)
        except asyncio.CancelledError:
            await publication
            raise

    async def receive(
        self, channel: str, *, timeout_seconds: float = DEFAULT_RECEIVE_SECONDS
    ) -> ChannelMessage | None:
        channel = _CHANNEL_NAME.validate_python(channel, strict=True)
        timeout_seconds = _RECEIVE_SECONDS.validate_python(timeout_seconds, strict=True)
        if timeout_seconds == 0:
            return await self._storage.pop_channel(channel)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        waiter = asyncio.Event()
        waiters = self._waiters.setdefault(channel, set())
        waiters.add(waiter)
        try:
            while True:
                # Clear before checking storage so a concurrent send can still signal us.
                waiter.clear()
                message = await self._storage.pop_channel(channel)
                if message is not None:
                    return message
                if loop.time() >= deadline:
                    return None
                try:
                    async with asyncio.timeout_at(deadline):
                        await waiter.wait()
                except TimeoutError:
                    return None
        finally:
            waiters.remove(waiter)
            if not waiters:
                del self._waiters[channel]


class ChannelSendArgs(BaseModel):
    channel: ChannelName
    value: JsonValue


class ChannelReceiveArgs(BaseModel):
    channel: ChannelName
    timeout_seconds: ReceiveSeconds = DEFAULT_RECEIVE_SECONDS


def register_channel_actions(registry: ActionRegistry, channels: Channels) -> None:
    async def send(args: ChannelSendArgs) -> ChannelMessage:
        return await channels.send(args.channel, args.value)

    async def receive(args: ChannelReceiveArgs) -> ChannelMessage | None:
        return await channels.receive(args.channel, timeout_seconds=args.timeout_seconds)

    registry.register(
        "channel_send",
        "Send or publish a JSON value to a shared FIFO channel for another tree or provider to read.",
        ChannelSendArgs,
        send,
    )
    registry.register(
        "channel_receive",
        "Wait to receive, read, and consume one message from a shared FIFO channel."
        " Return null on timeout.",
        ChannelReceiveArgs,
        receive,
    )
