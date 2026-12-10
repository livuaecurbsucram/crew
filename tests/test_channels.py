"""Named channel delivery with embedded SurrealDB and real asyncio tasks."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from test_storage import TestEmbedder

from crew.channels import Channels, register_channel_actions
from crew.executor import Executor
from crew.registry import ActionRegistry
from crew.storage import Storage

pytestmark = pytest.mark.anyio


async def test_channels_preserve_json_and_dequeue_in_order():
    async with Storage(TestEmbedder()) as store:
        channels = Channels(store)
        values = [None, {"large_count": 2**100, "tags": ["été", None, False]}, False, [0]]
        sent = [await channels.send("reports.incoming", value) for value in values]
        separate = await channels.send("reports.complete", "ready")
        assert [message["value"] for message in sent] == values
        assert len({message["id"] for message in sent}) == len(values)

        for expected in sent:
            assert expected["channel"] == "reports.incoming"
            assert await channels.receive("reports.incoming", timeout_seconds=0) == expected
        assert await channels.receive("reports.incoming", timeout_seconds=0) is None
        assert await channels.receive("reports.complete", timeout_seconds=0) == separate


async def test_concurrent_receivers_consume_each_message_once():
    async with Storage(TestEmbedder()) as store:
        channels = Channels(store)
        sent = [await channels.send("work", index) for index in range(8)]
        received = await asyncio.gather(
            *(channels.receive("work", timeout_seconds=0) for _ in range(16))
        )
        assert received.count(None) == 8
        assert {message["id"] for message in received if message is not None} == {
            message["id"] for message in sent
        }


async def test_publish_after_empty_check_wakes_reader(monkeypatch):
    async with Storage(TestEmbedder()) as store:
        channels = Channels(store)
        pop = store.pop_channel
        checked = asyncio.Event()
        finish_check = asyncio.Event()

        async def pause_after_empty_check(channel):
            message = await pop(channel)
            if message is None and not checked.is_set():
                checked.set()
                await finish_check.wait()
            return message

        monkeypatch.setattr(store, "pop_channel", pause_after_empty_check)
        async with asyncio.TaskGroup() as tasks:
            reader = tasks.create_task(channels.receive("updates"))
            await asyncio.wait_for(checked.wait(), 1)
            sent = await channels.send("updates", {"ready": True})
            finish_check.set()
            assert await asyncio.wait_for(reader, 1) == sent


async def test_cancelled_waiter_does_not_consume_a_future_message(monkeypatch):
    async with Storage(TestEmbedder()) as store:
        channels = Channels(store)
        pop = store.pop_channel
        checked = asyncio.Event()

        async def observe_pop(channel):
            message = await pop(channel)
            checked.set()
            return message

        monkeypatch.setattr(store, "pop_channel", observe_pop)
        async with asyncio.TaskGroup() as tasks:
            reader = tasks.create_task(channels.receive("updates"))
            await asyncio.wait_for(checked.wait(), 1)
            reader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await reader

        sent = await channels.send("updates", "one")
        assert await channels.receive("updates", timeout_seconds=0) == sent


async def test_timed_receive_does_not_poll_or_read_from_another_storage(monkeypatch):
    async with Storage(TestEmbedder()) as first_store, Storage(TestEmbedder()) as second_store:
        first = Channels(first_store)
        second = Channels(second_store)
        pop = AsyncMock(wraps=second_store.pop_channel)
        monkeypatch.setattr(second_store, "pop_channel", pop)
        sent = await first.send("updates", "private to first store")
        assert await second.receive("updates", timeout_seconds=0.02) is None
        pop.assert_awaited_once_with("updates")
        assert await first.receive("updates", timeout_seconds=0) == sent


async def test_channel_actions_are_searchable_and_run_in_a_tree():
    async with Storage(TestEmbedder()) as store:
        registry = ActionRegistry()
        register_channel_actions(registry, Channels(store))
        assert registry.search("publish a value", limit=1)[0]["name"] == "channel_send"
        assert registry.search("wait to read a message", limit=1)[0]["name"] == "channel_receive"
        result = await Executor(registry).execute(
            {
                "type": "sequence",
                "children": [
                    {
                        "type": "action",
                        "name": "channel_send",
                        "args": {"channel": "ready", "value": None},
                    },
                    {
                        "type": "action",
                        "name": "channel_receive",
                        "args": {"channel": "ready", "timeout_seconds": 0},
                    },
                    {
                        "type": "action",
                        "name": "channel_receive",
                        "args": {"channel": "ready", "timeout_seconds": 0},
                    },
                ],
            }
        )
        assert result.succeeded
        written, received, empty = result.children
        assert received.output == written.output
        assert written.output == {
            "id": written.output["id"],
            "channel": "ready",
            "value": None,
        }
        assert empty.output is None


async def test_invalid_names_timeouts_and_payloads_are_rejected():
    async with Storage(TestEmbedder()) as store:
        channels = Channels(store)
        for channel in ("", "with spaces", "../data", "a" * 129):
            with pytest.raises(ValidationError):
                await channels.send(channel, "value")
        for timeout in (-1, float("inf"), float("nan"), "2", True):
            with pytest.raises(ValidationError):
                await channels.receive("updates", timeout_seconds=timeout)
        with pytest.raises(ValidationError):
            await channels.send("updates", {"count": float("inf")})
        assert await channels.receive("updates", timeout_seconds=0) is None
