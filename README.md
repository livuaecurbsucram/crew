# Crew

Crew 0.0.1 runs asynchronous behavior trees through MCP and uses LangGraph to
turn an execution plan into independently planned trees.

```sh
uv sync --locked
uv run crew serve
```

The project pins Python 3.15.3, the latest stable release at setup. [Python releases](https://www.python.org/downloads/source/)

## MCP tools

`crew serve` exposes three tools over Streamable HTTP at
`http://127.0.0.1:8000/mcp` by default.

- `search` ranks registered leaves and returns their input schemas.
- `formulate` turns a natural-language plan and optional named inputs into proposed trees,
  ranked action matches, and a review or clarification for chat.
- `execute` validates a tree and starts a native MCP task. The task returns the status
  of each visited node, leaf results, and a top-level map of named outputs.

In Open WebUI, configure a Streamable HTTP MCP connection to Crew and enable
`formulate` for the chat. Provide the user’s goal as `plan` and any known values
as `inputs`. Show the proposal or clarification in chat before starting
execution. [Open WebUI MCP connections](https://docs.openwebui.com/features/extensibility/mcp/)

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

The execution StateGraph accepts named `inputs`. Use a JSON object such as
`{"$input": "quantity"}` in leaf arguments to read a supplied value. An action
with `"save_as": "total"` publishes its successful result in the graph’s
`outputs` map. A later leaf reads that result with `{"$output": "total"}`.
Parallel branches can share inputs and previous results. Their named outputs
become available after the parallel node completes.

## Channels between trees

Submit each tree as its own MCP `execute` task. One tree can wait on a channel
while another sends data. Channels are FIFO queues in the server's embedded
in-memory SurrealDB instance and last for the life of the Crew process. A
receive removes at most one message. When several receivers wait on the same
channel, each message goes to one receiver.

A receiver can start first. Give this root to `execute` and keep its task ID.

```json
{
  "type": "action",
  "name": "channel_receive",
  "args": {"channel": "editorial-drafts", "timeout_seconds": 15},
  "save_as": "received_draft"
}
```

Submit a second task with this sender root.

```json
{
  "type": "action",
  "name": "channel_send",
  "args": {"channel": "editorial-drafts", "value": {"title": "Weekly summary"}}
}
```

The receiver returns an envelope with `id`, `channel`, and `value`. A receive
returns `null` when its wait expires. Use `timeout_seconds: 0` for an immediate
check. Each tree keeps its own named outputs.

The `crew://behavior-tree-syntax` MCP resource explains when to use sequence,
selector, parallel, retry, timeout, and input and output references. The planning
workers use the same guide. Ask `formulate` for separate sender and receiver
trees and give them the same channel name.

## External providers

Crew stores external action definitions and invocation state in embedded
SurrealDB using `mem://`. Docker Model Runner produces the action vectors with
the 4-bit DWQ build of Qwen3-Embedding 8B. SurrealDB uses its HNSW index to
retrieve candidates for each planning intent. Crew embeds action descriptions in batches
of up to 64. Built-in leaves also appear in discovery.
[SurrealDB vector indexes](https://surrealdb.com/docs/learn/data-models/vector-search/vector-indexes)

Pull the embedding model, then start the server and example provider in separate
terminals.

```sh
docker model pull huggingface.co/mlx-community/Qwen3-Embedding-8B-4bit-DWQ
uv run crew serve
```

```sh
uv run python examples/invoice_service.py --url http://127.0.0.1:8000
```

The example registers `invoice_total` and `render_invoice` over a WebSocket. Crew
pushes each invocation to that connection and the worker returns its result on
the same socket. To try a sequence, pass these arguments to `execute` with a
task-capable MCP client.

```json
{
  "inputs": {"quantity": 3},
  "tree": {
    "type": "sequence",
    "children": [
      {
        "type": "action", "name": "invoice_total", "save_as": "total",
        "args": {"quantity": {"$input": "quantity"}, "unit_cents": 400}
      },
      {
        "type": "action", "name": "render_invoice", "save_as": "invoice",
        "args": {"reference": "INV-10", "total_cents": {"$output": "total"}}
      }
    ]
  }
}
```

Python providers can use `crew.provider.ProviderClient` to register and run
async handlers. Other clients can open `ws://127.0.0.1:8000/api/v1/providers/ws`
and send JSON text frames.

| Sender | Type | Fields |
| --- | --- | --- |
| Provider | `register` | `actions` with a name, description, input schema, and optional output schema per action. Also accepts a `provider_token`. |
| Crew | `registered` | `provider_id`, `token`, and the registered action names. |
| Crew | `invoke` | Invocation `id`, `action`, and `input`. |
| Provider | `result` | Invocation `id` and either `output` or `error`. |
| Crew | `result_ack` or `cancel` | Invocation `id`. |
| Crew | `error` | Numeric `code`, `message`, and invocation `id` when available. |

A provider can run concurrent invocations and return results in any order. Crew
fails in-flight invocations when the connection closes. Reconnect with the same
high-entropy `provider_token` and action catalog to recover the provider ID.
The invoice example reads that token from `CREW_INVOICE_PROVIDER_TOKEN`.

Configure `CREW_REGISTRATION_TOKEN` on the server and provider to require a
bearer token on the WebSocket handshake. The existing HTTP registration,
claim, and result endpoints support polling providers. An active WebSocket owns
delivery for its provider. Providers register again after the Crew process
restarts. Set `CREW_EMBEDDING_MODEL`, `CREW_EMBEDDING_URL`, and
`CREW_EMBEDDING_DIMENSION` to use another Docker Model Runner embedding model.

A connected provider can also call `await provider.channel_send(name, value)`
and `await provider.channel_receive(name, timeout_seconds=15)`. The same queues
are shared with behavior-tree actions, and a receive can wait while the socket
handles other invocations.

| Sender | Type | Fields |
| --- | --- | --- |
| Provider | `channel_send` | `request_id`, `channel`, and `value`. |
| Provider | `channel_receive` | `request_id`, `channel`, and optional `timeout_seconds`. |
| Provider | `channel_cancel` | The `request_id` of a pending receive. |
| Crew | `channel_result` | The `request_id` and `message` envelope, or `null` after a receive timeout. |
| Crew | `error` | The `request_id`, numeric `code`, and error `message` for a rejected channel request. |

Use a distinct `request_id` for each outstanding request. A cancellation has
no separate acknowledgement.

## Local host inventory

The dynamic inventory provider reads the host operating system's interface
table and assigned IPv4 and IPv6 addresses. Start Crew and run the example in a
separate terminal.

```sh
uv run python examples/network_inventory.py --url http://127.0.0.1:8000
```

Use `list_local_interfaces` for the interface names or
`list_local_ip_addresses` for structured addresses with their interface names.
Both actions use an empty `args` object.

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
renderer for models with different chat templates. `CREW_DMR_MODEL` and
`CREW_DMR_URL` configure the chat model and endpoint used by `formulate`.

## Verification

```sh
uv run --locked pytest
uv run --locked ruff check src tests
CREW_TEST_DMR=1 uv run --locked pytest
```

The live suite registers 256 test-only actions across 16 operational areas
over WebSocket. It checks top-one, top-three, and top-six retrieval on 64
held-out intents paired with near matches. Two chat-style plans exercise MCP
formulation, task execution, and combined results. Live chat cases also cover
an ambiguous request, conditional editorial approval, a channel handoff between
separately started tasks, and the local inventory provider. Use
`CREW_TEST_DMR=1 uv run --locked pytest -s tests/test_retrieval_benchmark.py`
to print the retrieval metrics.
