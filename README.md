# Crew

Crew 0.0.1 runs asynchronous behavior trees through MCP and uses LangGraph to
turn an execution plan into independently planned trees.

```sh
uv sync --locked
uv run crew serve
```

The project pins Python 3.15.3, the latest stable release at setup. [Python releases](https://www.python.org/downloads/source/)

## MCP tools

`crew serve` exposes two tools over Streamable HTTP at
`http://127.0.0.1:8000/mcp` by default. `search` ranks registered leaf
names and descriptions and returns their argument schemas. `execute` validates
the entire tree and starts a native MCP task. The task yields a tree-shaped
result with the status of each visited node, along with leaf outputs and errors.

Use a client that supports MCP 2026-07-28 and the tasks extension. FastMCP's client supports
task submission, status, results, and cancellation. [FastMCP client tasks](https://gofastmcp.com/docs/clients/tasks)

```python
import asyncio

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp_tasks import call_tool_task


async def main():
    transport = StreamableHttpTransport("http://127.0.0.1:8000/mcp")
    async with Client(transport, mode="2026-07-28") as client:
        matches = await client.call_tool("search", {"query": "add integers", "limit": 1})
        print(matches.structured_content)
        task = await call_tool_task(
            client,
            "execute",
            {"tree": {"type": "action", "name": "add", "args": {"left": 19, "right": 23}}},
        )
        print(task.task_id, await task.status())
        print((await task.result()).structured_content)


asyncio.run(main())
```

## Behavior tree nodes

| Node | Fields in addition to `type` | Behavior |
| --- | --- | --- |
| `sequence` | `children` | Runs in order and stops at the first failure. |
| `selector` | `children` | Runs in order and stops at the first success. |
| `parallel` | `children` | Runs children concurrently and succeeds when all succeed. |
| `inverter` | `child` | Flips the child status. |
| `retry` | `child`, `attempts` | Runs until the child succeeds or uses the total attempt count. |
| `timeout` | `child`, `seconds` | Cancels the child subtree and fails when the deadline expires. |
| `condition` | `name`, `args` | Calls a registered boolean predicate. |
| `action` | `name`, `args` | Calls a registered handler and captures its JSON output. The boolean `false` and handler errors are failures. |

Use `ActionRegistry.register()` with a name, description, Pydantic parameter
model, and async handler to add a leaf. Pass `kind="condition"` for predicates.
Pass the registry to `create_server()`, `Executor`, or the planning graph.
The default catalog includes `echo`, `add`, `sleep`, and `equals`.

## Plan with Docker Model Runner

With Docker Model Runner's host endpoint enabled and
`local/qwen3.8-27b:mxfp4` available, run the planner against a file or pipe a
plan through standard input. Start `crew serve` in another terminal before
running with `--execute`. Pass `--mcp-url` when the server uses a different URL.
[Docker Model Runner API](https://docs.docker.com/ai/model-runner/api-reference/)

```sh
printf '%s\n' 'Use two independent trees. One echoes "hello from crew". The other computes 19 + 23 with add.' |
  uv run crew plan - --execute
```

A supervisor delegates independent objectives to reusable LangGraph worker
subgraphs. Each worker proposes a JSON tree and can repair a validation error.
The review stage sends the validated trees as a prompt array in one request to
Docker Model Runner's OpenAI completions endpoint. `--execute` starts an MCP
task for each tree after all reviews pass. The CLI prints the trees, reviews,
and any task IDs and results as JSON.

Use `crew.planning.build_planning_graph()` to supply a chat model, registry,
worker subgraph, or batch reviewer. `build_worker_graph()` also runs on its own
for a single assignment. The Docker reviewer supports an injectable prompt
renderer for models with different chat templates.

## Verification

```sh
uv run --locked pytest
uv run --locked ruff check src tests
CREW_TEST_DMR=1 uv run --locked pytest tests/test_live_dmr.py
```
