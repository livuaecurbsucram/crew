"""Verify TOML settings and override precedence used by the CLI and Compose."""

from crew.config import load_config


def test_toml_routes_models_and_resolves_the_database_relative_to_the_file(tmp_path, monkeypatch):
    for name in ("CREW_CONTROL_TOKEN", "CREW_DMR_URL", "CREW_EMBEDDING_URL", "CREW_STORAGE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CREW_CONTAINER_NETWORK", "1")
    file = tmp_path / "crew.toml"
    file.write_text(
        '[server]\nport = 9000\ncontrol_token = "test-token"\n'
        '[planner]\nbase_url = "http://model:9001/v1"\nconcurrency = 2\n'
        '[embeddings]\nbase_url = "http://localhost:9002/v1"\ndimension = 256\n'
        '[storage]\nurl = "surrealkv://data/db"\n'
        '[openwebui]\nmcp_url = "http://crew:9000/mcp"\n'
    )
    config = load_config(file)
    assert config.server.port == 9000
    assert config.server.control_token.get_secret_value() == "test-token"
    assert config.planner.base_url == "http://model:9001/v1"
    assert config.planner.concurrency == 2
    assert config.embeddings.base_url == "http://host.docker.internal:9002/v1"
    assert config.embeddings.dimension == 256
    assert config.storage.url == f"surrealkv://{tmp_path / 'data' / 'db'}"
    assert config.openwebui.mcp_url == "http://crew:9000/mcp"

    monkeypatch.setenv("CREW_CONFIG", str(file))
    monkeypatch.setenv("CREW_CONTROL_TOKEN", "")
    monkeypatch.setenv("CREW_DMR_URL", "http://override:9003/v1")
    monkeypatch.setenv("CREW_STORAGE_URL", "mem://")
    overrides = load_config()
    assert overrides.server.control_token.get_secret_value() == "test-token"
    assert overrides.planner.base_url == "http://override:9003/v1"
    assert overrides.storage.url == "mem://"


def test_connection_urls_follow_configured_service_ports_and_paths(tmp_path):
    file = tmp_path / "crew.toml"
    file.write_text('[server]\nport = 9021\npath = "/crew/mcp"\n[openwebui]\nchat_port = 9022\n')
    config = load_config(file)
    assert config.local_mcp_url() == "http://127.0.0.1:9021/crew/mcp"
    assert config.openwebui.mcp_url == "http://crew:9021/crew/mcp"
    assert config.openwebui.chat_api_url == "http://crew-chat:9022/v1"
