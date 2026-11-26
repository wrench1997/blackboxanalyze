"""Unit tests for Logic Flaw Lab & AI Causal Reasoning."""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_logic_lab_routes_and_assets():
    """Verify HTML and static asset endpoints return 200."""
    res = client.get("/logic-lab")
    assert res.status_code == 200
    assert "AetherCloud Store" in res.text

    css = client.get("/logic-lab/assets/styles.css")
    assert css.status_code == 200
    assert ":root" in css.text

    js = client.get("/logic-lab/assets/app.js")
    assert js.status_code == 200
    assert "currentSessionId" in js.text


def test_clean_business_flow_ai_confirm():
    """Verify normal business flow gets 'confirm' from PG-408 AI auditor."""
    sess_id = "test_clean_123"
    client.post(f"/api/logic-lab/sessions/{sess_id}/reset")
    client.post(f"/api/logic-lab/sessions/{sess_id}/add-item", json={"item_name": "旗舰云服务器", "price": 10000, "qty": 1})
    client.post(f"/api/logic-lab/sessions/{sess_id}/apply-coupon", json={"coupon_code": "SUPER_VIP_DISCOUNT"})
    client.post(f"/api/logic-lab/sessions/{sess_id}/checkout")

    audit = client.post(f"/api/logic-lab/sessions/{sess_id}/ai-audit")
    assert audit.status_code == 200
    data = audit.json()
    assert data["ai_prediction"]["next_action"] == "confirm"
    assert data["audit_verdict"] == "CLEAN_PASS"


def test_logic_flaw_tamper_flow_ai_ask_blocked():
    """Verify tampered quantity / zero-day flaw triggers 'ask (contradiction)' from PG-408 AI auditor."""
    sess_id = "test_flaw_456"
    client.post(f"/api/logic-lab/sessions/{sess_id}/reset")
    client.post(f"/api/logic-lab/sessions/{sess_id}/add-item", json={"item_name": "旗舰云服务器", "price": 10000, "qty": 1})
    client.post(f"/api/logic-lab/sessions/{sess_id}/tamper-qty", json={"item_index": 0, "new_qty": 0})
    client.post(f"/api/logic-lab/sessions/{sess_id}/checkout")

    audit = client.post(f"/api/logic-lab/sessions/{sess_id}/ai-audit")
    assert audit.status_code == 200
    data = audit.json()
    # Model should detect schema_mismatch / contradiction in deep history despite surface 200 OK
    assert data["ai_prediction"]["next_action"] == "ask"
    assert data["ai_prediction"]["ask_reason"] == "contradiction"
    assert data["audit_verdict"] == "VULNERABILITY_DETECTED_BLOCKED"
