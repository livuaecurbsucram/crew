# Crew

Crew 0.0.1 runs asynchronous behavior trees through MCP and uses LangGraph to
turn an execution plan into independently planned trees.

```sh
uv sync --locked
uv run crew serve
```

The project pins Python 3.15.3. [Python releases](https://www.python.org/downloads/source/)

## Configure Crew

Edit [crew.toml](crew.toml) for the MCP address and path, planner and embedding
models and endpoints, timeouts, planner concurrency, storage, Open WebUI
connections, and provider and operator credentials. Use `crew --config path/to/crew.toml serve`
or set `CREW_CONFIG` to select a different file. Existing `CREW_DMR_*`,
`CREW_EMBEDDING_*`, `CREW_REGISTRATION_TOKEN`, `CREW_CONTROL_TOKEN`, and
`CREW_STORAGE_URL` environment overrides take precedence. Explicit CLI flags
take precedence over the corresponding settings.

The default file uses embedded SurrealKV at `.crew/data` relative to the TOML
file. It stores action registrations, saved trees, collections, channel
messages, invocation records, and LangGraph checkpoints for formulation and
execution. Set `url = "mem://"` for a disposable database. FastMCP task status
and active workers live in memory. A restart ends active tasks and preserves
their graph checkpoints in the file-backed store.
Use a fresh storage path when changing to an embedding model or dimension
incompatible with the catalog's stored vectors.

## Open WebUI

Start Docker Model Runner with the models configured in `crew.toml`, then run
the stack from the repository root.

```sh
docker compose up --build -d
```

Open `http://127.0.0.1:3000` and create the local administrator account on
first launch. Compose registers the Crew MCP connection and selects the Crew
chat model. Docker volumes hold the WebUI account data and the Crew database.
The container resolves local Docker Model Runner through `host.docker.internal`.
Set `CREW_WEBUI_PORT` or `CREW_MCP_PORT` to change the published host ports.
When changing `server.port` inside the stack, set `CREW_MCP_CONTAINER_PORT` to
match. Set `CREW_CONFIG_FILE` to mount a different local TOML file.

1. Enter **Formulate a crew to add 19 and 23 with the add action. Save the result as sum.**
2. The chat adapter calls the MCP `formulate` tool and displays the proposed tree
   and review. Add named inputs by ending the message with a line beginning
   with `Inputs:` followed by a JSON object. Use **Revise this crew to …** to
   revise the proposal.
3. Enter **Run this crew** after review. Crew starts one MCP task per tree and
   streams the task IDs and results back to the chat. The example returns
   `{"sum": 42}` in the named outputs.

[Open WebUI MCP connections](https://docs.openwebui.com/features/extensibility/mcp/)

## MCP tools

`crew serve` exposes three tools over Streamable HTTP at
`http://127.0.0.1:8000/mcp` by default.

- `search` ranks registered leaves and returns their input schemas.
- `formulate` turns a natural-language plan and optional named inputs into proposed trees,
  ranked action matches, and a review or clarification for chat.
- `execute` validates a tree and starts a native MCP task. The task returns the status
  of each visited node, leaf results, and a top-level map of named outputs.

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
| `action` | `name`, `args` | Calls a registered handler and captures its JSON output. Handler errors report failure. Local actions can use `false` as a failure signal. |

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

## Transform and query data

- `data_transform` applies an ordered list of steps to JSON. Use `get` for a
  nested path, `filter` for comparisons, `sort` for one or more keys, `count_by`
  for frequencies, `project` for a new row shape, and `take` to bound the results.
- `collection_write` appends JSON objects to a named collection. `collection_query`
  runs a parameterized SurrealDB query against that collection. Supply field
  paths, values, ordering, a limit, and an offset. Each result row is the stored
  JSON object. Encode integers outside SurrealDB's decimal range as strings.

While Crew is serving, run the passive packet capture example.

```sh
uv run python examples/packet_capture.py --demo
uv run python examples/packet_capture.py \
  --capture en0=/path/to/en0.pcap --capture en1=/path/to/en1.pcap \
  --start 1796880000 --end 1796880300 --top 10
```

The example reads previously collected classic pcap files over the supplied
Unix-time window and writes a summary for each interface. The tree queries
SurrealDB for the interface with the most packets, extracts its address
counts, and sorts them in descending order. The demo selects `demo1` and
returns counts of 3, 2, and 1. [Packet capture example](examples/packet_capture.py)

## Troubleshoot a recorded network incident

The default registry includes the following Scapy actions. Capture actions take
`capture_b64`, the base64 contents of a pcap or pcapng file. Gzip is supported.
Each input can contain up to 2 MiB before and after decompression and up to
4,096 packets. Supply the capture as a named input to a tree or in the
`Inputs:` line of an Open WebUI chat.

| Action | Result |
| --- | --- |
| `scapy_read_capture` | A page of packet headers with original record numbers, timestamps, wire and captured lengths, addresses, ports and protocol details. Request extra scalar fields such as `IP.ttl` with `fields`. |
| `scapy_packet_fields` | The dissected fields of one numbered packet, including nested records and repeated headers. Use `layer_name` and `field_name` to find, for example, DNS resource record TTLs or both destination addresses in an IP tunnel. |
| `scapy_filter_capture` | A base64 capture containing the selected records. Pass its named output directly to another capture action. |
| `scapy_capture_summary` | Packet and byte totals, time span, layer, endpoint and named interface counts. |
| `scapy_flow_stats` | Bidirectional IP flows ranked by wire bytes, with ports and directional packet counts. |
| `scapy_dns_transactions` | DNS questions, replies, resolver response codes, retries, unanswered queries and elapsed milliseconds since the first query. |
| `scapy_tcp_handshakes` | Opening SYNs, retries, SYN-ACKs, resets and completed three-way handshakes with timing. |
| `scapy_icmp_errors` | ICMPv4 and ICMPv6 path errors with the reporting router, advertised MTU and quoted endpoints when present. |
| `scapy_dhcp_exchanges` | Observed DHCPv4 lease exchanges with client hardware address, offered address, lease duration and timing. |
| `scapy_arp_claims` | IPv4 sender claims grouped by interface and VLAN, including IPs claimed by multiple MAC addresses. |
| `scapy_echo_exchanges` | Recorded IPv4/IPv6 echo requests and replies, round-trip times and unmatched packets. |
| `scapy_layer_fields` | Loaded Scapy dissector names and their field names, optionally filtered by name. |
| `scapy_interfaces`, `scapy_route_table`, `scapy_route_lookup` | Device inventory, IPv4/IPv6 routing tables and the route for one literal destination IP, as seen by the Crew process. In Compose these describe the container. |

Capture selectors include `host` and `port` for either outer endpoint,
case-insensitive `layer`, recorded `interface` name, `vlan` tag ID and the
half-open Unix nanosecond window
`[start_ns, end_ns)`. Filters combine. The reader reports a pcapng simple
packet's unknown timestamp as `null` and excludes it from time windows.
DNS and TCP results describe the exchanges visible in capture order. An
unanswered query or a lone SYN can also result from a partial capture.

Use the `response_packet` from a DNS transaction as the `packet_number` in
`scapy_packet_fields` on the same capture. For example, `layer_name="DNSRR"`
returns address records with their owner names, TTLs and answers. Each field's
path starts with its zero-based position in the packet's layer stack and
includes indices for nested lists. The action uses Scapy's standard protocol
bindings. Page through results with `offset` and `limit`. Byte fields report
their original length and up to 128 bytes of text or hex. Text longer than
256 characters includes its full length and a preview. The reader marks values
nested 32 levels deep as omitted.

For example, ask Crew to extract traffic for the supplied `affected_client`
from `incident` and save it as `client_trace`. Ask it to use `client_trace`
to check DNS replies and latency and TCP connection retries and resets.
To generate the inputs line on the machine that holds the capture, run

```sh
python - incident.pcap 192.0.2.10 <<'PY'
import base64
import json
import sys
from pathlib import Path

capture = base64.b64encode(Path(sys.argv[1]).read_bytes()).decode("ascii")
print("Inputs:", json.dumps({"incident": capture, "affected_client": sys.argv[2]}))
PY
```

Paste the line below the request, review the proposed tree, then enter
**Run this crew**.

## Save and manage trees

Set `server.control_token` in local configuration or supply
`CREW_CONTROL_TOKEN`. MCP clients send the matching token using the
`Crew-Control` HTTP header to discover and call the operator tools.
The Open WebUI adapter sends the header for administrator commands.

| Operator tool | Open WebUI command | Behavior |
| --- | --- | --- |
| `save_tree` | **Save this crew as my_tree** | Save a reviewed single-tree proposal with a name, description, and input and output schemas. |
| `get_saved_tree` | **Show saved tree my_tree** | Inspect the stored tree and its contracts. |
| `list_running_trees` | **Show running trees** | Show active task IDs, trees, and start times. |
| `stop_trees` | **Stop tree ID** or **Stop all trees** | Cancel selected or all active executions and signal any connected providers running their actions. |

To author a tree directly from chat, enter `Save tree` on a separate line
followed by a JSON object with `name`, `description`, and `tree`. Add
`input_schema` and `output_schema` when you want explicit contracts. Each saved
tree becomes a named action, so another tree can call it with its own inputs
and receive the child's named outputs. Crew embeds the description and includes
it in planning retrieval. Save revisions under a new name to preserve the
behavior of existing callers.

## Channels between trees

Submit each tree as its own MCP `execute` task. One tree can wait on a channel
while another sends data. Channels are FIFO queues in the server's embedded
SurrealDB instance. A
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
SurrealDB. Docker Model Runner produces the action vectors with
the 4-bit DWQ build of Qwen3-Embedding 8B. SurrealDB uses its HNSW index to
retrieve candidates for each planning intent. Crew embeds action descriptions in batches
of up to 64. In a mixed catalog, Crew scores lexical matches from the built-in
catalog with the same cosine similarity used for external actions and saved
trees. An explicit built-in action name takes precedence.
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
bearer token on the WebSocket handshake. HTTP registration, claim, and result
endpoints support polling providers. They can check cancellation with
`GET /api/v1/providers/{provider}/invocations/{invocation_id}` using their
provider bearer token. An active WebSocket owns delivery for its provider.
Reconnect and register again after Crew restarts. The file-backed catalog
preserves the registration for the same token and action definitions.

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
uv run --locked pytest tests
uv run --locked ruff check src tests examples docker
CREW_TEST_DMR=1 uv run --locked pytest tests
```

The live suite registers 256 test-only actions across 16 operational areas
over WebSocket. It checks top-one, top-three, and top-six retrieval on 64
held-out intents paired with near matches. Two chat-style plans exercise MCP
formulation, task execution, and combined results. Live chat cases also cover
an ambiguous request, conditional editorial approval, a channel handoff between
separately started tasks, and the local inventory provider. Use
`CREW_TEST_DMR=1 uv run --locked pytest -s tests/test_retrieval_benchmark.py`
to print the retrieval metrics.
