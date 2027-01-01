"""The MCP server's own database login is derived from DATABASE_URL."""

import pytest
from pydantic import ValidationError

from support_agents.mcp import session
from support_agents.settings import Settings

URL = "postgresql://owner:secret@db.local:5433/school?sslmode=require"


def _settings(**overrides) -> Settings:
    values = {"mcp_database_user": None, "mcp_database_password": None, **overrides}
    return Settings(_env_file=None, database_url=URL, **values)


def test_mcp_login_keeps_the_same_database_and_escapes_the_password() -> None:
    settings = _settings(mcp_database_user="reader", mcp_database_password="p@ss/1")
    assert settings.mcp_database_url == (
        "postgresql://reader:p%40ss%2F1@db.local:5433/school?sslmode=require"
    )


def test_without_an_mcp_login_the_main_url_is_used() -> None:
    assert _settings().mcp_database_url == URL


@pytest.mark.parametrize(
    "login",
    [
        {"mcp_database_user": "reader"},
        {"mcp_database_password": "x"},
    ],
)
def test_incomplete_login_is_rejected(login: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        _settings(**login)


def test_server_process_receives_only_the_mcp_login(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(mcp_database_user="reader", mcp_database_password="pw")
    monkeypatch.setattr(session, "get_settings", lambda: settings)
    env = session._server_parameters().env
    assert env["DATABASE_URL"] == settings.mcp_database_url
    assert not any("secret" in value for value in env.values())
    # The server reads the same .env, so its settings must load with the login already applied.
    server = Settings(
        _env_file=None,
        database_url=env["DATABASE_URL"],
        mcp_database_user="reader",
        mcp_database_password="pw",
    )
    assert server.mcp_database_url == env["DATABASE_URL"]
