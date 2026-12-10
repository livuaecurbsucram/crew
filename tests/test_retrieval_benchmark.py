"""Measure ranked action discovery through MCP, Docker Model Runner, and SurrealDB."""

import asyncio
import os
from collections import Counter
from dataclasses import dataclass

import pytest
from action_catalog import VOCABULARY_QUERIES, SearchCase, make_catalog
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from mcp_types import LATEST_PROTOCOL_VERSION

from crew.provider import ProviderClient

_SHORTLIST_SIZE = 6


@dataclass(frozen=True)
class RankedResult:
    case: SearchCase
    candidates: list[str]

    @property
    def rank(self) -> int:
        if self.case.key in self.candidates:
            return self.candidates.index(self.case.key) + 1
        return _SHORTLIST_SIZE + 1

    @property
    def beats_neighbor(self) -> bool:
        neighbor = self.case.near_neighbor
        if self.rank > _SHORTLIST_SIZE:
            return False
        if neighbor not in self.candidates:
            return True
        return self.rank < self.candidates.index(neighbor) + 1


def test_retrieval_fixture_has_distinct_actions_and_balanced_labeled_intents():
    catalog = make_catalog()
    actions = catalog.registrations
    assert make_catalog() == catalog
    assert len(actions) == len(catalog.names) == 256
    assert len({action["description"] for action in actions}) == 256
    assert len({action["name"] for action in actions}) == 256
    assert len(VOCABULARY_QUERIES) == len({case.key for case in VOCABULARY_QUERIES}) == 64
    coverage = Counter(catalog.area_by_key[case.key] for case in VOCABULARY_QUERIES)
    assert coverage == dict.fromkeys(catalog.area_by_key.values(), 4)
    for case in VOCABULARY_QUERIES:
        assert case.near_neighbor in catalog.names and case.near_neighbor != case.key
        action = next(action for action in actions if action["name"] == catalog.names[case.key])
        assert case.query.casefold() != action["description"].casefold()


@pytest.mark.anyio
@pytest.mark.skipif(os.getenv("CREW_TEST_DMR") != "1", reason="requires local Docker Model Runner")
async def test_ranked_retrieval_across_256_websocket_actions(http_mcp_url, record_property):
    catalog = make_catalog()
    names = {name: key for key, name in catalog.names.items()}
    semaphore = asyncio.Semaphore(4)

    async with (
        ProviderClient(http_mcp_url, catalog.registrations) as provider,
        Client(
            StreamableHttpTransport(http_mcp_url),
            mode=LATEST_PROTOCOL_VERSION,
            timeout=90,
        ) as mcp,
    ):
        assert provider.registration is not None
        assert set(provider.registration["actions"]) == set(names)

        async def search(case: SearchCase) -> RankedResult:
            async with semaphore:
                response = await mcp.call_tool(
                    "search", {"query": case.query, "limit": _SHORTLIST_SIZE}
                )
            hits = response.structured_content["result"]
            assert len(hits) == len({hit["name"] for hit in hits}) == _SHORTLIST_SIZE
            assert [hit["score"] for hit in hits] == sorted(
                (hit["score"] for hit in hits), reverse=True
            )
            return RankedResult(case, [names.get(hit["name"], hit["name"]) for hit in hits])

        results = await asyncio.gather(*(search(case) for case in VOCABULARY_QUERIES))

    n = len(results)

    def hit_rate(limit: int) -> float:
        return sum(result.rank <= limit for result in results) / n

    metrics = {
        "hit@1": hit_rate(1),
        "hit@3": hit_rate(3),
        "hit@6": hit_rate(6),
        "MRR@6": sum(1 / result.rank for result in results if result.rank <= _SHORTLIST_SIZE) / n,
        "near_neighbor_win_rate": sum(result.beats_neighbor for result in results) / n,
    }
    report = ", ".join(f"{name}={score:.3f}" for name, score in metrics.items())
    print(f"256 actions, {n} intents across 16 areas. {report}")
    for name, score in metrics.items():
        record_property(name, score)

    failures = "\n".join(
        f"{result.case.key} at rank {result.rank}: {result.candidates}"
        for result in results
        if result.rank > 1
    )
    for name, minimum in {
        "hit@1": 0.80,
        "hit@3": 0.93,
        "hit@6": 0.97,
        "MRR@6": 0.88,
        "near_neighbor_win_rate": 0.95,
    }.items():
        assert metrics[name] >= minimum, f"{name} target {minimum:.2f}. {report}\n{failures}"
