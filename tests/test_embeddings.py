"""The wire contract of the Docker Model Runner embedding adapter."""

import json
from collections.abc import Callable

import httpx
import pytest
from openai import AsyncOpenAI

from crew import embeddings
from crew.embeddings import DMREmbedder


def use_mock_runner(monkeypatch, handle_request: Callable[[httpx.Request], httpx.Response]):
    def create_client(**kwargs):
        return AsyncOpenAI(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle_request))
        )

    monkeypatch.setattr(embeddings, "AsyncOpenAI", create_client)


def vectors_response(items: list[tuple[int, list[float]]]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "object": "list",
            "model": "local-embeddings",
            "data": [
                {"index": index, "embedding": vector, "object": "embedding"}
                for index, vector in items
            ],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        },
    )


@pytest.mark.anyio
async def test_batches_descriptions_and_preserves_input_order(monkeypatch):
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://localhost:12434/engines/v1/embeddings"
        calls.append(json.loads(request.content))
        return vectors_response([(1, [0.5, 0.3]), (0, [-0.1, 0.9])])

    use_mock_runner(monkeypatch, respond)
    embedder = DMREmbedder(base_url="http://localhost:12434/engines/v1", dimension=2)
    assert await embedder.embed([]) == []
    assert await embedder.embed(["Currency conversion", "Weather forecast"]) == [
        [-0.1, 0.9],
        [0.5, 0.3],
    ]
    assert calls == [
        {
            "encoding_format": "float",
            "input": ["Currency conversion", "Weather forecast"],
            "model": "huggingface.co/mlx-community/Qwen3-Embedding-8B-4bit-DWQ",
        }
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("model", "add_instruction"),
    [("huggingface.co/mlx-community/Qwen3-Embedding-8B-4bit-DWQ", True), ("local/custom", False)],
)
async def test_formats_qwen_queries_for_retrieval(monkeypatch, model, add_instruction):
    purpose = "Given a dollar amount, find the equivalent in pounds."

    def respond(request: httpx.Request) -> httpx.Response:
        (document,) = json.loads(request.content)["input"]
        if add_instruction:
            assert document.startswith("Instruct: Retrieve descriptions of actions")
            assert document.endswith(f"\nQuery: {purpose}")
        else:
            assert document == purpose
        return vectors_response([(0, [0.3, 0.5])])

    use_mock_runner(monkeypatch, respond)
    assert await DMREmbedder(model, dimension=2).embed_query(purpose) == [0.3, 0.5]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("items", "message"),
    [
        ([(0, [0.3, 0.5]), (0, [0.4, 0.7])], "one indexed vector"),
        ([(0, [0.3, 0.5])], "one indexed vector"),
        ([(0, [0.3, 0.5]), (1, [0.4])], "did not return 2 dimensions"),
    ],
)
async def test_rejects_invalid_embedding_response(monkeypatch, items, message):
    use_mock_runner(monkeypatch, lambda request: vectors_response(items))
    with pytest.raises(ValueError, match=message):
        await DMREmbedder(dimension=2).embed(["first", "second"])


def test_reads_model_runner_configuration(monkeypatch):
    monkeypatch.setenv("CREW_EMBEDDING_MODEL", "local/custom")
    monkeypatch.setenv("CREW_EMBEDDING_URL", "http://localhost:12400/engines/v1")
    monkeypatch.setenv("CREW_EMBEDDING_DIMENSION", "1024")
    embedder = DMREmbedder.from_env()
    assert embedder.model == "local/custom"
    assert embedder.base_url == "http://localhost:12400/engines/v1"
    assert embedder.dimension == 1024


@pytest.mark.anyio
async def test_large_catalog_is_embedded_in_bounded_batches(monkeypatch):
    sizes = []

    def respond(request: httpx.Request) -> httpx.Response:
        batch = json.loads(request.content)["input"]
        sizes.append(len(batch))
        return vectors_response(
            [
                (index, [float(document), 0.0])
                for index, document in reversed(list(enumerate(batch)))
            ]
        )

    use_mock_runner(monkeypatch, respond)
    documents = [str(number) for number in range(256)]
    result = await DMREmbedder(dimension=2).embed(documents)
    assert sizes == [64] * 4
    assert result == [[float(number), 0.0] for number in range(256)]
