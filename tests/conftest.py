"""These tests exercise Crew's asyncio runtime."""

import pytest


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
