"""These tests exercise Crew's asyncio runtime."""

import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator

import pytest


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def http_mcp_url(free_tcp_port: int) -> Iterator[str]:
    host, port = "127.0.0.1", free_tcp_port
    command = [sys.executable, "-m", "crew", "serve", "--port", str(port)]
    environment = dict(os.environ, FASTMCP_DOCKET_URL="memory://", CREW_STORAGE_URL="mem://")

    with tempfile.TemporaryFile(dir=os.getenv("PANE_SCRATCH_DIR")) as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
        )
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    with socket.create_connection((host, port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                log.seek(0)
                output = log.read().decode(errors="replace")
                pytest.fail(f"Crew's MCP server did not start at {host}:{port}\n{output}")

            yield f"http://{host}:{port}/mcp"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
