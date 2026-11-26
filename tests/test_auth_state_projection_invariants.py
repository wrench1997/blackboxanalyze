"""Invariants for the `auth_state` projection.

Two things must hold, and neither was pinned by a test before:

1. The projected field list is the ontology's `auth_state` field list.  The ontology is the authority
   (see `tests/test_pg331_presence_token_contract.py` for the same discipline applied to presence tokens);
   a projection that silently grows or loses a field becomes a representation drift that only shows up
   much later.
2. The projection is **invariant to credential identity**.  The user asked for a local site whose account
   and password are both `admin`, and the packaged-app run against it produced exactly the same
   `auth_state` fields as the old `local-tester` fixture account
   (`session-observe-ui-ff43c952` vs `session-observe-ui-e26adb5f`: both `state=observed`,
   `session_role_class=authenticated`, `imported_cookie_count=1`).  That is the property we want, but it
   must be *enforced*: a future refactor that copies `source` wholesale would leak the credential into the
   axes.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.auth_state_projection import AUTH_STATE_FIELDS, auth_state_from_ledger

ROOT = Path(__file__).resolve().parents[1]
ONTOLOGY = ROOT / "research" / "pg331_web_token_ontology_v1.json"


def _ledger(*, user: str, password: str, cookie_value: str, auth_state: str = "observed") -> dict:
    """A ledger shaped like the app's export, carrying credential material in `source`."""
    return {
        "events": [
            {
                "type": "session_import_observed",
                "sequence": 7,
                "payload": {
                    "auth": {
                        "auth_state": auth_state,
                        "session_role_class": "authenticated",
                        "auth_scope_class": "single_origin",
                        "cookie_count_bucket": "one",
                        "credential_class_present": True,
                        "http_only_cookie_present": True,
                        "secure_cookie_present": False,
                        "classification_basis": "cookie_name_shape",
                    },
                    "source": {
                        "mode": "cookie_jar",
                        # The projection must never copy these.
                        "user": user,
                        "password": password,
                        "cookie": cookie_value,
                    },
                    "imported_cookie_count": 1,
                    "raw_cookie_persisted": False,
                    "session_secret_persisted": False,
                },
            }
        ]
    }


def test_the_projected_fields_are_exactly_the_ontology_auth_state_fields() -> None:
    ontology = json.loads(ONTOLOGY.read_text(encoding="utf-8-sig"))
    declared = tuple(ontology["axes"]["auth_state"]["fields"])
    assert AUTH_STATE_FIELDS == declared, (AUTH_STATE_FIELDS, declared)


def test_the_projection_is_invariant_to_credential_identity() -> None:
    """`admin`/`admin` and the old fixture account must produce identical axis values."""
    admin = auth_state_from_ledger(_ledger(user="admin", password="admin", cookie_value="sid-admin-1"))
    fixture = auth_state_from_ledger(
        _ledger(user="local-tester", password="local-only-not-a-secret", cookie_value="sid-fixture-2"))
    assert admin is not None and fixture is not None
    assert admin["fields"] == fixture["fields"]
    assert admin["fields"]["state"] == "observed"
    assert admin["fields"]["session_role_class"] == "authenticated"


def test_no_credential_material_reaches_the_projection() -> None:
    secrets = ("admin-hunter2", "s3cret-pw", "sid-abc-999")
    projection = auth_state_from_ledger(
        _ledger(user=secrets[0], password=secrets[1], cookie_value=secrets[2]))
    assert projection is not None
    serialized = json.dumps(projection, ensure_ascii=False)
    for secret in secrets:
        assert secret not in serialized, secret


def test_a_not_observed_session_stays_not_observed() -> None:
    """A ledger whose auth_state is not `observed` must not be turned into an observation."""
    assert auth_state_from_ledger(
        _ledger(user="admin", password="admin", cookie_value="x", auth_state="not_observed")) is None
    assert auth_state_from_ledger({"events": []}) is None


def test_the_three_boolean_fields_project_to_the_documented_words() -> None:
    """`secure_cookie_present` could only ever be `false` until the HTTPS fixture existed.

    `_boolean_word()` renders booleans as `present` / `absent`, passes those words through, and degrades
    anything else to `unknown`.  All three directions are pinned: a refactor that let the raw boolean
    through would put JSON `true`/`false` into a token axis that expects words.

    (I first wrote this expecting `"true"`/`"false"`; the run failed with `'present' == 'true'` -- the code
    was right and my assumption was wrong.  That is exactly why the mapping is pinned now.)
    """
    for flag in ("credential_class_present", "secure_cookie_present", "http_only_cookie_present"):
        on = _ledger(user="admin", password="admin", cookie_value="c")
        off = _ledger(user="admin", password="admin", cookie_value="c")
        odd = _ledger(user="admin", password="admin", cookie_value="c")
        on["events"][0]["payload"]["auth"][flag] = True
        off["events"][0]["payload"]["auth"][flag] = False
        odd["events"][0]["payload"]["auth"][flag] = "maybe"

        projected_on = auth_state_from_ledger(on)
        projected_off = auth_state_from_ledger(off)
        projected_odd = auth_state_from_ledger(odd)
        assert projected_on is not None and projected_off is not None and projected_odd is not None

        assert projected_on["fields"][flag] == "present", (flag, projected_on["fields"][flag])
        assert projected_off["fields"][flag] == "absent", (flag, projected_off["fields"][flag])
        assert projected_odd["fields"][flag] == "unknown", (flag, projected_odd["fields"][flag])
        assert isinstance(projected_on["fields"][flag], str)


def test_a_secure_httponly_session_projects_secure_and_httponly_present() -> None:
    """Mirrors what `scripts/run_local_admin_login_https_e2e.py` actually sets over TLS."""
    ledger = _ledger(user="admin", password="admin", cookie_value="sid-tls")
    auth = ledger["events"][0]["payload"]["auth"]
    auth["secure_cookie_present"] = True
    auth["http_only_cookie_present"] = True
    projected = auth_state_from_ledger(ledger)
    assert projected is not None
    assert projected["fields"]["secure_cookie_present"] == "present"
    assert projected["fields"]["http_only_cookie_present"] == "present"
