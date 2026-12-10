"""Operator access and cooperative cancellation of running trees."""

import asyncio
import hmac
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Literal

from fastmcp.server.dependencies import get_http_headers
from fastmcp.utilities.authorization import AuthCheck, AuthContext
from pydantic import BaseModel, JsonValue

CONTROL_TAG = "crew-control"


def control_access(token: str | None) -> AuthCheck:
    def allowed(context: AuthContext) -> bool:
        if CONTROL_TAG not in context.component.tags:
            return True
        supplied = get_http_headers().get("crew-control", "")
        return bool(token and supplied and hmac.compare_digest(token.encode(), supplied.encode()))

    return allowed


class RunningTree(BaseModel):
    run_id: str
    tree: dict[str, JsonValue]
    started_at: datetime
    status: Literal["running", "stopping"] = "running"


class RunningTrees:
    def __init__(self) -> None:
        self._runs: dict[str, tuple[RunningTree, asyncio.Task]] = {}

    @contextmanager
    def track(self, run_id: str, tree: dict[str, JsonValue]) -> Iterator[None]:
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("A tree must run in an asyncio task")
        run = RunningTree(run_id=run_id, tree=tree, started_at=datetime.now(UTC))
        self._runs[run_id] = (run, task)
        try:
            yield
        finally:
            self._runs.pop(run_id, None)

    def list(self) -> list[RunningTree]:
        return [run for run, _ in self._runs.values()]

    def stop(self, run_ids: list[str] | None) -> list[str]:
        selected = list(self._runs) if run_ids is None else dict.fromkeys(run_ids)
        stopping = []
        for run_id in selected:
            if tracked := self._runs.get(run_id):
                run, task = tracked
                if run.status == "running" and task.cancel("Stopped by Crew operator"):
                    run.status = "stopping"
                if run.status == "stopping":
                    stopping.append(run_id)
        return stopping
