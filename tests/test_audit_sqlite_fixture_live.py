import os

import httpx
import pytest

from app.audit_local_fixture import LocalFixture


@pytest.mark.parametrize("method", ["get", "post"])
def test_active_sql_fixture_executes_a_read_only_sqlite_query(method):
    if os.environ.get("BBA_SQLITE_SQL_FIXTURE_LIVE") != "1":
        pytest.skip("set BBA_SQLITE_SQL_FIXTURE_LIVE=1 for isolated disposable SQLite fixture")

    target = LocalFixture(**({"active_probe_sql_get": True} if method == "get" else
        {"active_probe_sql_post": True}))
    try:
        assert target.attestation["network"] == "none"
        assert target.attestation["readonly_root"] is True
        assert target.attestation["mounts"] == []
        assert target.attestation["reset_strategy"] == "stateless_read_only_reset_v1"
        with httpx.Client(timeout=5) as client:
            def request(route, value):
                if method == "get":
                    return client.get(target.origin + route, params={"q": value})
                return client.post(target.origin + route, data={"q": value})

            baseline = request("/vuln/sql-search", "1")
            candidate = request("/vuln/sql-search", "1 OR 1=1")
            repaired = request("/clean/sql-search", "1 OR 1=1")
            quote_error = request("/vuln/sql-search", "'")

        assert baseline.status_code == candidate.status_code == repaired.status_code == 200
        assert baseline.json() == {"rows": 1}
        assert candidate.json() == {"rows": 2}
        assert repaired.json() == {"rows": 0}
        assert quote_error.status_code == 400
        assert quote_error.json() == {"error_class": "query_rejected"}
        assert "DIFFERENTIAL" not in candidate.text
    finally:
        target.close()
