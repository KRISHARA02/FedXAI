"""Hospital client tokens for the gRPC transport: exact match only, nothing built in (SEC-03, SEC-04)."""

from backend.core.config import settings
from backend.core.security import validate_client_credentials


def test_only_the_registered_token_of_that_client_is_accepted(monkeypatch):
    monkeypatch.setattr(settings, "CLIENT_TOKENS", {"client_1": "a-long-random-token", "client_2": "another-random-token"})
    assert validate_client_credentials("client_1", "a-long-random-token")
    assert not validate_client_credentials("client_1", "another-random-token")  # someone else's token
    assert not validate_client_credentials("client_1", "token_hosp_anything")  # a guessed prefix
    assert not validate_client_credentials("client_1", "")  # no token, no access
    assert not validate_client_credentials("client_1", None)
    assert not validate_client_credentials("client_9", "a-long-random-token")  # unknown client


def test_no_tokens_are_built_in(monkeypatch):
    monkeypatch.delenv("CLIENT_TOKENS_JSON", raising=False)
    from backend.core.config import Settings

    assert Settings().CLIENT_TOKENS == {}
