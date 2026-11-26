import pytest

from app.sensitive_query import is_sensitive_query_name


@pytest.mark.parametrize("name", [
    "access_token", "refresh-token", "refreshToken", "auth_token",
    "client-secret", "clientSecret", "session_id", "sessionID",
    "X-Amz-Signature", "X-Amz-Security-Token", "apiKey", "privateKey",
    "csrfToken", "ａｕｔｈ＿ｔｏｋｅｎ", "t.o.k.e.n", "to\x00ken", "s.e.c.r.e.t",
])
def test_credential_and_session_query_aliases_are_detected(name):
    assert is_sensitive_query_name(name)


@pytest.mark.parametrize("name", [
    "author", "tokenized", "session_view", "token_type", "cookie_consent", "search", "page",
])
def test_harmless_names_are_not_rejected_by_substring(name):
    assert not is_sensitive_query_name(name)
