"""Opt-in test of the installed local model and the public CLI."""

import json
import os
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.getenv("CREW_TEST_DMR") != "1", reason="requires local Docker Model Runner")
def test_plan_review_and_execute_with_local_model(http_mcp_url):
    process = subprocess.run(
        [sys.executable, "-m", "crew", "plan", "-", "--execute", "--mcp-url", http_mcp_url],
        input=(
            "Create two independent behavior trees. The first uses echo to return "
            'the exact string "hello from crew". The second uses add to compute '
            "19 + 23. Include one tree for each objective in that order."
        ),
        capture_output=True,
        text=True,
        timeout=360,
        check=False,
    )
    assert process.returncode == 0, process.stderr or process.stdout

    result = json.loads(process.stdout)
    assert len(result["trees"]) == 2
    assert [review["matches"] for review in result["reviews"]] == [True, True]
    assert [item["result"]["output"] for item in result["execution"]] == ["hello from crew", 42]
    assert all(item["result"]["status"] == "success" for item in result["execution"])
    task_ids = [item["task_id"] for item in result["execution"]]
    assert all(task_ids) and len(set(task_ids)) == 2
