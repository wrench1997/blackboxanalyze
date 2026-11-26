"""Bounded observation of server-side template interpolation sites.

`app/audit_param_role.py` names only *JavaScript* write surfaces.  For an implementation
whose XSS story lives in server templates (NodeGoat: `swig` with `autoescape: false`, and the
whole helmet/CSP block commented out), that leaves the product saying "no injection surface
recorded" -- true, but easy to misread as "the page has no write points".

This module observes the template half, without pretending to know semantics:

* it counts interpolation **positions** by class (attribute value / text node / script block /
  URL-bearing attribute / style attribute), because the same interpolation is inert in a text
  node and dangerous in an attribute;
* it reports whether autoescape was observed **disabled** from a config surface, and refuses
  to infer "enabled" from absence (that would be a safety claim from missing evidence);
* it returns counts, classes and digests only -- never template text, variable names, or file
  paths.

Everything here is a static candidate observation.  It does not evaluate runtime effect, does
not claim reachability, and holds no finding authority.
"""
from __future__ import annotations

import hashlib
import re

SCHEMA = "bba-template-render-surface-observation-v1"

#: Interpolation delimiters for the template dialects we actually met.  Anything else is
#: reported as `unknown_dialect` rather than silently counted as zero sites.
_DIALECTS = {
    "swig_jinja": re.compile(r"\{\{.*?\}\}|\{%.*?%\}", re.S),
    "erb": re.compile(r"<%[=-]?.*?-?%>", re.S),
    "handlebars": re.compile(r"\{\{\{?.*?\}?\}\}", re.S),
    "php_short_echo": re.compile(r"<\?=.*?\?>", re.S),
}

#: Attributes whose interpolated value the browser will treat as a URL.
_URL_ATTRIBUTES = frozenset({
    "href", "src", "action", "formaction", "data", "poster", "cite", "background",
    "longdesc", "usemap", "manifest", "codebase", "xlink:href",
})

#: Config shapes that mean "autoescape was explicitly turned off".  Absence of these is
#: reported as `not_observed`, never as "escaping is on".
_AUTOESCAPE_DISABLED = (
    re.compile(r"autoescape\s*['\"]?\s*:\s*false", re.I),
    re.compile(r"autoescape\s*=\s*False"),
    re.compile(r"autoescape\s*:\s*false", re.I),
    re.compile(r"['\"]autoescape['\"]\s*,\s*false", re.I),
)

#: Upper bounds; over these the observation is `partial` instead of being truncated.
MAX_TEMPLATE_BYTES = 512 * 1024
MAX_TEMPLATES = 64
MAX_SITES = 4096

_ATTR_CLASSES = (
    ("url_attribute", _URL_ATTRIBUTES),
    ("style_attribute", frozenset({"style"})),
    ("event_handler_attribute", frozenset({
        "onclick", "onerror", "onload", "onmouseover", "onfocus", "onsubmit", "onchange"})),
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _dialect_for(text: str):
    """Pick the dialect that actually matches.  Prefer the one with the most hits."""
    best, best_count = None, 0
    for name, pattern in _DIALECTS.items():
        count = len(pattern.findall(text))
        if count > best_count:
            best, best_count = name, count
    return best, best_count


def _attribute_position(text: str, site_start: int, site_end: int):
    """Classify the interpolation by the attribute it sits in, if any.

    Scans back from the site to the nearest `<`; if an attribute name that is not yet closed
    appears between them, the site is inside that attribute's value.
    """
    prefix = text[max(0, site_start - 400):site_start]
    tag_start = prefix.rfind("<")
    if tag_start < 0:
        return None
    fragment = prefix[tag_start + 1:]
    # A `>` between that `<` and the site means the tag already closed: the site sits in
    # element content, not in an attribute.  (Stripping the closed portion and continuing
    # would read JS like `var note = "` as an attribute named `note`.)
    if ">" in fragment:
        return None
    match = re.search(r"([A-Za-z_:][-A-Za-z0-9_:.]*)\s*=\s*[\"']?[^\"'>]*$", fragment)
    if not match:
        return None
    return match.group(1).lower()


def _classify_position(text: str, site_start: int, site_end: int) -> str:
    attribute = _attribute_position(text, site_start, site_end)
    if attribute is not None:
        for name, allowed in _ATTR_CLASSES:
            if attribute in allowed:
                return name
        return "attribute_value"
    # `<script>` block?  Look for an unclosed script open before the site.
    lowered = text[:site_start].lower()
    open_index = lowered.rfind("<script")
    close_index = lowered.rfind("</script")
    if open_index > close_index:
        return "script_block"
    return "text_node"


def observe_template(text: str) -> dict:
    """Observe one template's interpolation sites.  Returns counts/classes only."""
    if not isinstance(text, str):
        raise TypeError("template_must_be_text")
    raw = text.encode("utf-8")
    truncated = len(raw) > MAX_TEMPLATE_BYTES
    if truncated:
        text = raw[:MAX_TEMPLATE_BYTES].decode("utf-8", "ignore")

    dialect, matches = _dialect_for(text)
    position_counts: dict[str, int] = {}
    sites = 0
    overflow = False
    if dialect is not None:
        for match in _DIALECTS[dialect].finditer(text):
            if sites >= MAX_SITES:
                overflow = True
                break
            sites += 1
            position = _classify_position(text, match.start(), match.end())
            position_counts[position] = position_counts.get(position, 0) + 1

    autoescape_disabled = any(pattern.search(text) for pattern in _AUTOESCAPE_DISABLED)
    state = ("partial" if truncated or overflow else
             "observed" if dialect is not None and sites > 0 else "not_observed")
    return {
        "schema": SCHEMA,
        "state": state,
        "dialect": dialect or "unknown_dialect",
        "interpolation_site_count": sites,
        "position_counts": dict(sorted(position_counts.items())),
        "autoescape": ("observed_disabled" if autoescape_disabled
                       else "not_observed"),
        "template_sha256": _digest(text),
        "truncated": truncated,
        "site_overflow": overflow,
        # Boundaries travel with the observation so a reader cannot upgrade it by accident.
        "runtime_effect": "not_evaluated",
        "reachability": "not_established",
        "linkage_to_parameters": "not_established",
        "finding_authority": False,
        "raw_template_included": False,
        "variable_names_included": False,
        "file_paths_included": False,
    }


def summarize(observations) -> dict:
    """Aggregate per-template observations into one bounded task-level summary."""
    rows = [row for row in observations if isinstance(row, dict) and row.get("schema") == SCHEMA]
    if not rows:
        return {
            "schema": "bba-template-render-surface-summary-v1",
            "state": "not_observed",
            "template_count": 0,
            "interpolation_site_count": 0,
            "position_counts": {},
            "autoescape": "not_observed",
            "runtime_effect": "not_evaluated",
            "reachability": "not_established",
            "finding_authority": False,
        }
    positions: dict[str, int] = {}
    for row in rows:
        for key, value in (row.get("position_counts") or {}).items():
            positions[key] = positions.get(key, 0) + value
    states = {row.get("state") for row in rows}
    autoescape = ("observed_disabled" if any(
        row.get("autoescape") == "observed_disabled" for row in rows) else "not_observed")
    return {
        "schema": "bba-template-render-surface-summary-v1",
        "state": ("partial" if "partial" in states else "observed"),
        "template_count": len(rows),
        "interpolation_site_count": sum(row.get("interpolation_site_count") or 0 for row in rows),
        "position_counts": dict(sorted(positions.items())),
        "autoescape": autoescape,
        "dialects": sorted({row.get("dialect") for row in rows if row.get("dialect")}),
        # A summary of *sites*, never of effects.
        "runtime_effect": "not_evaluated",
        "reachability": "not_established",
        "linkage_to_parameters": "not_established",
        "finding_authority": False,
    }
