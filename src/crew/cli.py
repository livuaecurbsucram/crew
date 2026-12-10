"""Command-line entry points for the MCP server and Docker-backed planner."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from crew.builtins import default_registry

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_PATH = "/mcp"


async def _plan(args: argparse.Namespace) -> dict[str, Any]:
    from crew.planning import (
        DMR_BASE_URL,
        DMR_MODEL,
        build_planning_graph,
        make_dmr_model,
        make_dmr_reviewer,
    )

    plan = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
    if not plan.strip():
        raise ValueError("The plan must contain at least one objective")

    registry = default_registry()
    model = {"model": args.model or DMR_MODEL, "base_url": args.base_url or DMR_BASE_URL}
    graph = build_planning_graph(
        make_dmr_model(**model),
        registry,
        reviewer=make_dmr_reviewer(**model),
    )
    state = await graph.ainvoke({"plan": plan}, config={"max_concurrency": args.concurrency})
    output = {"trees": state["trees"], "reviews": state["reviews"]}

    if args.execute and all(review["matches"] for review in output["reviews"]):
        from fastmcp import Client
        from fastmcp.client.transports import StreamableHttpTransport
        from fastmcp_tasks import call_tool_task

        transport = StreamableHttpTransport(args.mcp_url)
        async with Client(transport, mode="2026-07-28") as client:
            tasks = await asyncio.gather(
                *(
                    call_tool_task(client, "execute", {"tree": item["tree"]})
                    for item in output["trees"]
                )
            )
            results = await asyncio.gather(*(task.result() for task in tasks))
            output["execution"] = [
                {"task_id": task.task_id, "result": result.structured_content}
                for task, result in zip(tasks, results, strict=True)
            ]

    return output


def main() -> int:
    parser = argparse.ArgumentParser(prog="crew")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Serve the tools over Streamable HTTP")
    serve.add_argument("--host", default=DEFAULT_HOST)
    serve.add_argument("--port", default=DEFAULT_PORT, type=int)
    serve.add_argument("--path", default=DEFAULT_PATH)
    plan = commands.add_parser("plan", help="Generate and review trees with Docker Model Runner")
    plan.add_argument("file", help="Plan file, or - to read from standard input")
    plan.add_argument("--model", help="Override the Docker Model Runner model ID")
    plan.add_argument("--base-url", help="Override the Docker Model Runner OpenAI base URL")
    plan.add_argument(
        "--concurrency", type=int, default=4, help="Maximum concurrent planning agents"
    )
    plan.add_argument("--execute", action="store_true", help="Run the reviewed trees as MCP tasks")
    plan.add_argument(
        "--mcp-url",
        default=f"http://{DEFAULT_HOST}:{DEFAULT_PORT}{DEFAULT_PATH}",
        help="Streamable HTTP MCP endpoint for --execute",
    )
    args = parser.parse_args()
    if args.command == "serve":
        from crew.server import create_server

        create_server(registration_token=os.getenv("CREW_REGISTRATION_TOKEN")).run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
            path=args.path,
            stateless_http=True,
            json_response=False,
            host_origin_protection="auto",
        )
        return 0

    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    try:
        output = asyncio.run(_plan(args))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"crew: {exc}\n")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if not all(review["matches"] for review in output["reviews"]):
        return 1
    return int(any(item["result"]["status"] != "success" for item in output.get("execution", [])))
