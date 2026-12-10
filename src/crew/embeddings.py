"""Semantic embeddings from Docker Model Runner's OpenAI-compatible API."""

import math
import os
from collections.abc import Sequence
from typing import Protocol

from openai import AsyncOpenAI

DEFAULT_EMBEDDING_MODEL = "huggingface.co/mlx-community/Qwen3-Embedding-8B-4bit-DWQ"
DEFAULT_EMBEDDING_URL = "http://127.0.0.1:12434/engines/v1"
DEFAULT_EMBEDDING_DIMENSION = 4096

_EMBEDDING_BATCH_SIZE = 64
_QUERY_INSTRUCTION = "Retrieve descriptions of actions that carry out this objective."


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class DMREmbedder:
    """Batch action descriptions and encode queries with a model served by DMR."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        *,
        base_url: str = DEFAULT_EMBEDDING_URL,
        api_key: str = "docker-model-runner",
        dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        timeout: float = 180.0,
    ) -> None:
        if type(dimension) is not int or dimension < 1:
            raise ValueError("Embedding dimension must be a positive integer")
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.dimension = dimension
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> DMREmbedder:
        try:
            dimension = int(
                os.environ.get("CREW_EMBEDDING_DIMENSION", str(DEFAULT_EMBEDDING_DIMENSION))
            )
        except ValueError as exc:
            raise ValueError("CREW_EMBEDDING_DIMENSION must be a positive integer") from exc
        return cls(
            os.environ.get("CREW_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            base_url=os.environ.get("CREW_EMBEDDING_URL", DEFAULT_EMBEDDING_URL),
            dimension=dimension,
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        inputs = list(texts)
        if not inputs:
            return []
        vectors = []
        async with AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=1,
        ) as client:
            for start in range(0, len(inputs), _EMBEDDING_BATCH_SIZE):
                batch = inputs[start : start + _EMBEDDING_BATCH_SIZE]
                response = await client.embeddings.create(
                    model=self.model, input=batch, encoding_format="float"
                )
                items = sorted(response.data, key=lambda item: item.index)
                if [item.index for item in items] != list(range(len(batch))):
                    raise ValueError(
                        "Embedding response did not contain one indexed vector per input"
                    )
                for item in items:
                    vector = item.embedding
                    if not isinstance(vector, list) or len(vector) != self.dimension:
                        raise ValueError(
                            f"Embedding model {self.model!r} did not return {self.dimension} dimensions"
                        )
                    if any(
                        type(value) not in (int, float) or not math.isfinite(value)
                        for value in vector
                    ):
                        raise ValueError(
                            f"Embedding model {self.model!r} returned non-finite values"
                        )
                    vectors.append(vector)
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        if "qwen3-embedding" in self.model.casefold():
            text = f"Instruct: {_QUERY_INSTRUCTION}\nQuery: {text}"
        (vector,) = await self.embed([text])
        return vector
