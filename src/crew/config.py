"""Typed settings for the Crew CLI, server, and chat adapter."""

import os
import tomllib
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from crew.embeddings import DEFAULT_EMBEDDING_DIMENSION, DEFAULT_EMBEDDING_MODEL
from crew.planning.dmr import DMR_BASE_URL, DMR_MODEL


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ServerSettings(Settings):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    path: str = "/mcp"
    control_token: SecretStr | None = None
    registration_token: SecretStr | None = None
    invocation_timeout: float = Field(default=60, gt=0)

    @field_validator("path")
    @classmethod
    def validate_path(cls, path: str) -> str:
        if not path.startswith("/") or path.startswith("//") or "?" in path or "#" in path:
            raise ValueError("Server path must be an absolute URL path")
        return path


class PlannerSettings(Settings):
    model: str = DMR_MODEL
    base_url: str = DMR_BASE_URL
    api_key: SecretStr = SecretStr("docker-model-runner")
    timeout: float = Field(default=180, gt=0)
    concurrency: int = Field(default=4, ge=1)
    search_limit: int = Field(default=6, ge=1)
    max_attempts: int = Field(default=2, ge=1)
    mcp_url: str | None = None


class EmbeddingSettings(Settings):
    model: str = DEFAULT_EMBEDDING_MODEL
    base_url: str = DMR_BASE_URL
    api_key: SecretStr = SecretStr("docker-model-runner")
    dimension: int = Field(default=DEFAULT_EMBEDDING_DIMENSION, ge=1)
    timeout: float = Field(default=180, gt=0)


class StorageSettings(Settings):
    url: str = "mem://"

    @field_validator("url")
    @classmethod
    def validate_url(cls, url: str) -> str:
        if url != "mem://" and (
            not url.startswith("surrealkv://") or not url.removeprefix("surrealkv://").strip()
        ):
            raise ValueError("Storage URL must use mem:// or name a directory with surrealkv://")
        return url


class OpenWebUISettings(Settings):
    mcp_url: str = "http://crew:8000/mcp"
    chat_api_url: str = "http://crew-chat:8081/v1"
    chat_host: str = "0.0.0.0"
    chat_port: int = Field(default=8081, ge=1, le=65535)
    timeout: float = Field(default=300, gt=0)


class CrewConfig(Settings):
    server: ServerSettings = Field(default_factory=ServerSettings)
    planner: PlannerSettings = Field(default_factory=PlannerSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    openwebui: OpenWebUISettings = Field(default_factory=OpenWebUISettings)

    def local_mcp_url(self) -> str:
        if self.planner.mcp_url:
            return self.planner.mcp_url
        host = "127.0.0.1" if self.server.host in {"0.0.0.0", "::"} else self.server.host
        if ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{self.server.port}{self.server.path}"


_ENV_OVERRIDES = {
    "CREW_CONTROL_TOKEN": ("server", "control_token"),
    "CREW_REGISTRATION_TOKEN": ("server", "registration_token"),
    "CREW_DMR_MODEL": ("planner", "model"),
    "CREW_DMR_URL": ("planner", "base_url"),
    "CREW_EMBEDDING_MODEL": ("embeddings", "model"),
    "CREW_EMBEDDING_URL": ("embeddings", "base_url"),
    "CREW_EMBEDDING_DIMENSION": ("embeddings", "dimension"),
    "CREW_STORAGE_URL": ("storage", "url"),
}


def load_config(path: str | Path | None = None) -> CrewConfig:
    """Load crew.toml and apply deployment overrides."""
    explicit = path or os.getenv("CREW_CONFIG")
    file = Path(explicit or "crew.toml")
    if explicit or file.exists():
        with file.open("rb") as source:
            values = tomllib.load(source)
    else:
        values = {}

    for variable, (section, field) in _ENV_OVERRIDES.items():
        if override := os.getenv(variable):
            values.setdefault(section, {})[field] = override

    if os.getenv("CREW_CONTAINER_NETWORK") == "1":
        for section, override in (
            ("planner", "CREW_DMR_URL"),
            ("embeddings", "CREW_EMBEDDING_URL"),
        ):
            settings = values.setdefault(section, {})
            url = urlsplit(settings.get("base_url", DMR_BASE_URL))
            if not os.getenv(override) and url.hostname in {"127.0.0.1", "localhost", "::1"}:
                port = f":{url.port}" if url.port is not None else ""
                settings["base_url"] = urlunsplit(
                    url._replace(netloc=f"host.docker.internal{port}")
                )

    config = CrewConfig.model_validate(values)
    webui = config.openwebui
    overrides = {}
    if "mcp_url" not in webui.model_fields_set:
        overrides["mcp_url"] = f"http://crew:{config.server.port}{config.server.path}"
    if "chat_api_url" not in webui.model_fields_set:
        overrides["chat_api_url"] = f"http://crew-chat:{webui.chat_port}/v1"
    if overrides:
        config = config.model_copy(update={"openwebui": webui.model_copy(update=overrides)})

    url = config.storage.url
    if url.startswith("surrealkv://"):
        directory = Path(url.removeprefix("surrealkv://")).expanduser()
        resolved = (file.resolve().parent / directory).resolve()
        config = config.model_copy(
            update={"storage": StorageSettings(url=f"surrealkv://{resolved}")}
        )
    return config
