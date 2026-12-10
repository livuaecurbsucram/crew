"""Set the Open WebUI connection URLs from the local Crew configuration."""

import hmac
import json
import math
import os
import tomllib
from pathlib import Path
from urllib.parse import urlsplit


def main() -> None:
    with Path("/config/crew.toml").open("rb") as config_file:
        config = tomllib.load(config_file)
    webui = config.get("openwebui", {})
    server = config.get("server", {})
    embeddings = config.get("embeddings", {})
    mcp = webui.get(
        "mcp_url", f"http://crew:{server.get('port', 8000)}{server.get('path', '/mcp')}"
    )
    chat = webui.get("chat_api_url", f"http://crew-chat:{webui.get('chat_port', 8081)}/v1")
    token = os.getenv("CREW_CONTROL_TOKEN") or server.get("control_token")
    # Keep the MCP control token out of the model client configuration.
    chat_key = (
        hmac.digest(token.encode(), b"crew-openwebui", "sha256").hex() if token else "crew-local"
    )
    embedding_url = embeddings.get("base_url", "http://host.docker.internal:12434/engines/v1")
    endpoint = urlsplit(embedding_url)
    if endpoint.hostname in {"127.0.0.1", "localhost", "::1"}:
        host = "host.docker.internal"
        if endpoint.port is not None:
            host = f"{host}:{endpoint.port}"
        embedding_url = endpoint._replace(netloc=host).geturl()

    os.environ.update(
        {
            "TOOL_SERVER_CONNECTIONS": json.dumps(
                [
                    {
                        "url": mcp,
                        "path": "",
                        "type": "mcp",
                        "auth_type": "none",
                        "key": None,
                        "config": {"enable": True},
                        "info": {"id": "crew", "name": "Crew"},
                    }
                ],
                separators=(",", ":"),
            ),
            "OPENAI_API_BASE_URLS": chat,
            "OPENAI_API_KEYS": chat_key,
            "DEFAULT_MODELS": "crew",
            "AIOHTTP_CLIENT_TIMEOUT": str(math.ceil(webui.get("timeout", 300))),
            "RAG_EMBEDDING_ENGINE": "openai",
            "RAG_OPENAI_API_BASE_URL": embedding_url,
            "RAG_OPENAI_API_KEY": embeddings.get("api_key", "docker-model-runner"),
            "RAG_EMBEDDING_MODEL": embeddings.get(
                "model", "huggingface.co/mlx-community/Qwen3-Embedding-8B-4bit-DWQ"
            ),
        }
    )
    os.execvp("bash", ["bash", "start.sh"])


if __name__ == "__main__":
    main()
