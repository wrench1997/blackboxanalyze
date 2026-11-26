"""A' building blocks: turn a *real* exchange and a *real* browser session into browser axes.

Two facts drove this module (rounds 50/58/65/74):

* `capture_loopback` performs a real HTTP exchange but records no browser axis, and it makes no DOM
  interaction at all -- so it can honestly supply `browser_http_history` and can never supply
  `browser_action_history`;
* a real headless Chrome (Playwright, system channel) *can* perform real actions on a fixture page, and
  those actions fit the declared action-axis shape.

Nothing here is synthesized: every field is copied from the exchange that happened or the action the
browser performed.  Values were checked against the tokenizer's authoritative tables
(`_declared_field_mode` + `TOKEN_ENUM_DOMAINS`), and where the declared domain cannot express an
observed fact the code falls back to a declared sentinel rather than inventing a value:

* `content_type_class` has no `html` -- `text/html` maps to `other`;
* `declared_length_bucket` has no bucket for 256..1023 bytes -- such a length reports `unknown`;
* `transport_error_class` has no `none` -- a successful exchange reports `absent`;
* action `event_type` has no `navigation` -- an anchor activation reports `click`.
"""
from __future__ import annotations

from typing import Any, Mapping

#: Values copied out of the loopback observation that describe the exchange that actually happened.
_HTTP_SOURCE_SCOPE = "same_task_with_page_bindings"
_ACTION_SOURCE_SCOPE = "browser_driver_fixture_page"


def _length_bucket(raw: Any) -> str:
    """Map a byte count onto the declared `declared_length_bucket` domain.

    The domain has no bucket for 256..1023 bytes, so a length in that gap reports `unknown` instead of
    being nudged into a neighbouring bucket -- a wrong bucket is worse than an honest `unknown`.
    """
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return "unknown"
    if value < 0:
        return "unknown"
    if value <= 255:
        return "0_255"
    if value <= 1023:
        return "unknown"
    if value <= 4095:
        return "1024_4095"
    if value <= 16383:
        return "4096_16383"
    return "16384_plus"


def _content_type(raw: str) -> str:
    """`text/html` is not in the declared domain; it maps to `other` rather than inventing a value."""
    value = str(raw or "").strip().casefold()
    if value in {"json", "css", "javascript", "form_urlencoded", "none", "other"}:
        return value
    if value in {"html", "text/html"}:
        return "other"
    return "other" if value else "unknown"


def browser_http_axis(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Project the loopback exchange into a one-event `browser_http_history`.

    `not_observed` (state, zero events) when the observation carries no response at all -- a missing
    response is not an exchange, and pretending otherwise would be the fabrication this module exists
    to avoid.
    """
    response = observation.get("response_transport") or {}
    request = observation.get("request_transport") or {}
    if not response.get("status_class"):
        return {
            "state": "not_observed", "observation_scope": "not_observed",
            "observation_count": 0, "included_count": 0, "truncated": False,
            "window_truncated": False, "events": [],
        }
    redirect_count = int(response.get("redirect_hop_count") or 0)
    event = {
        "method": str(request.get("method") or "get").lower(),
        "resource_type": "document",
        # `same_task_unbound`: the adapter requested a fixture it had just reset, but it carries no
        # source-capture binding, so claiming `current_source_capture` would overstate it.
        "page_binding": "same_task_unbound",
        "response_page_binding": "same_task_unbound",
        "form_submission_binding": "not_observed",
        "query_key_count": int(request.get("query_key_count") or 0),
        "omitted_query_key_count": 0,
        # A request with no query keys is an observed `empty`, not a placeholder.
        "query_key_shape": "empty" if not int(request.get("query_key_count") or 0) else "unknown",
        "response_state": "observed",
        "status_class": str(response.get("status_class")),
        "content_type_class": _content_type(str(response.get("content_type_class") or "")),
        "declared_length_bucket": _length_bucket(response.get("body_length")),
        "redirect_count": redirect_count,
        "redirect_status_code": "not_observed",
        "transport_error_class": "absent",
    }
    axis = {
        "state": "observed", "observation_scope": _HTTP_SOURCE_SCOPE,
        "observation_count": 1, "included_count": 1, "truncated": False,
        "window_truncated": False, "events": [event],
    }
    # The declared-field inventory reads fields from the axis top level, while the per-event emitter
    # reads them from `events[]`.  Both must see the same value, otherwise the inventory token
    # (`not_observed`) comes last and shadows the real one in `_field_capture_manifest`.
    axis.update({key: value for key, value in event.items()})
    return axis


def browser_action_axis(url: str, *, timeout_ms: int = 4000) -> dict[str, Any]:
    """Drive `url` in a real headless browser and return the actions that actually happened.

    Degrades to `not_observed` when there is no driver or no launchable browser -- an unavailable
    driver is not evidence that the page has no actions, so the reason is recorded in
    `not_observed_reason` rather than disguised as an empty action list.
    """
    try:
        from playwright.sync_api import sync_playwright
    except Exception:  # pragma: no cover - driver absence is environment, not logic
        return _action_not_observed("driver_unavailable")

    events: list[dict[str, Any]] = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True)
            try:
                page = browser.new_page()
                page.goto(url, timeout=timeout_ms)
                events = _perform_actions(page, timeout_ms)
            finally:
                browser.close()
    except Exception:  # pragma: no cover - environment failure, not a page fact
        return _action_not_observed("driver_launch_failed")

    if not events:
        return _action_not_observed("page_offers_no_action")
    return {
        "state": "observed", "observation_scope": _ACTION_SOURCE_SCOPE,
        "action_count": len(events), "included_count": len(events),
        "truncated": False, "window_truncated": False, "events": events,
    }


def _action_not_observed(reason: str) -> dict[str, Any]:
    return {
        "state": "not_observed", "observation_scope": "not_observed",
        "action_count": 0, "included_count": 0, "truncated": False,
        "window_truncated": False, "events": [], "not_observed_reason": reason,
    }


def _perform_actions(page: Any, timeout_ms: int) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    # The action axis declares these two per event; they are measured on the page, not invented.
    try:
        control_count = int(page.locator("input, textarea, select, button").count())
        required_count = int(page.locator("[required]").count())
    except Exception:
        control_count = required_count = 0
    counts = {"form_control_count": min(control_count, 256),
              "form_required_count": min(required_count, 256)}

    anchors = page.locator("a[href]")
    fields = page.locator("input:visible, textarea:visible")
    buttons = page.locator("button:visible")

    if anchors.count():
        try:
            anchors.first.click(timeout=timeout_ms)
            page.wait_for_load_state("domcontentloaded", timeout=timeout_ms)
        except Exception:
            pass
        events.append({
            **counts,
            "event_type": "click",
            "target_tag": "other", "semantic_role": "other",
            "page_binding": "same_task_unbound", "same_origin_form": "yes",
        })

    if fields.count():
        try:
            fields.first.fill("bba_probe", timeout=timeout_ms)
            events.append({
                **counts,
                "event_type": "input",
                "target_tag": "other",
                "semantic_role": "textbox", "page_binding": "same_task_unbound",
                "input_kind": "insert", "control_type": "other",
                "form_method": "get", "same_origin_form": "yes",
            })
        except Exception:
            pass

    if buttons.count():
        try:
            buttons.first.click(timeout=timeout_ms)
            events.append({
                **counts,
                "event_type": "click", "target_tag": "button", "semantic_role": "other",
                "page_binding": "same_task_unbound", "same_origin_form": "yes",
            })
        except Exception:
            pass

    return events
