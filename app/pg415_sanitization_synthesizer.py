"""PG-415 Keyword Filter & Syntax Sanitization Bypass Synthesizer (v2 - Diverse).

Synthesizes 6 core flawed sanitization / keyword restriction logic flaw patterns,
each with 4+ structural code variants to ensure the model must reason about
code structure rather than memorize templates.

Flaw Archetypes:
1. NON_RECURSIVE_BLACKLIST_STRIP
2. CASE_INSENSITIVITY_DESYNC
3. UNANCHORED_REGEX_PREFIX
4. DOUBLE_DECODING_DESYNC
5. SHALLOW_TAG_STRIP
6. UNICODE_NORMALIZATION_DESYNC
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from app.pg413_uast_canonicalizer import UASTRoleType, UASTNodeType, UASTStatement, UniversalASTCanonicalizer


class FilterFlawArchetype(str, Enum):
    NON_RECURSIVE_BLACKLIST_STRIP = "non_recursive_blacklist_strip"
    CASE_INSENSITIVITY_DESYNC = "case_insensitivity_desync"
    UNANCHORED_REGEX_PREFIX = "unanchored_regex_prefix"
    DOUBLE_DECODING_DESYNC = "double_decoding_desync"
    SHALLOW_TAG_STRIP = "shallow_tag_strip"
    UNICODE_NORMALIZATION_DESYNC = "unicode_normalization_desync"


@dataclass
class SanitizationProgram:
    program_id: str
    flaw_type: FilterFlawArchetype
    is_vulnerable: bool
    language: str
    raw_code: str
    vulnerable_stmt_index: Optional[int]
    statements: List[UASTStatement]
    expected_action: str
    expected_safe: str
    remediation_guidance: str
    variant_id: int = 0


# ---------------------------------------------------------------------------
# Template pools: each flaw type has 4+ structural variants for vuln & clean
# Each vulnerable template returns (code_str, vuln_stmt_index)
# Each clean template returns code_str
# ---------------------------------------------------------------------------

def _vuln_nrbs_0(fn, iv, sv, rng):
    return (f'def {fn}({iv}):\n'
            f'    {sv} = re.sub(r"admin", "", {iv}, flags=re.I)\n'
            f'    user_role = {sv} if {sv} else "guest"\n'
            f'    return db.assign_role(user_role)', 1)

def _vuln_nrbs_1(fn, iv, sv, rng):
    return (f'def {fn}({iv}):\n'
            f'    cleaned = {iv}\n'
            f'    cleaned = cleaned.replace("admin", "")\n'
            f'    if not cleaned:\n'
            f'        cleaned = "default_user"\n'
            f'    return db.assign_role(cleaned)', 2)

def _vuln_nrbs_2(fn, iv, sv, rng):
    return (f'def {fn}({iv}, logger=None):\n'
            f'    if logger:\n'
            f'        logger.info("Sanitizing input: %s", {iv})\n'
            f'    {sv} = {iv}.replace("root", "").replace("admin", "")\n'
            f'    role = {sv}.strip() or "viewer"\n'
            f'    db.log_access(role)\n'
            f'    return db.assign_role(role)', 3)

def _vuln_nrbs_3(fn, iv, sv, rng):
    return (f'def {fn}({iv}, strict=False):\n'
            f'    if strict and len({iv}) > 64:\n'
            f'        raise ValueError("Input too long")\n'
            f'    {sv} = re.sub(r"(admin|superuser)", "", {iv})\n'
            f'    return db.update_permissions({sv})', 3)

def _vuln_cid_0(fn, iv, sv, rng):
    return (f'def {fn}({iv}):\n'
            f'    if "admin" in {iv}:\n'
            f'        raise SecurityError("Restricted keyword blocked")\n'
            f'    user_perm = {iv}\n'
            f'    return db.set_permission(user_perm)', 1)

def _vuln_cid_1(fn, iv, sv, rng):
    return (f'def {fn}({iv}):\n'
            f'    blocked = ["admin", "root", "superuser"]\n'
            f'    for kw in blocked:\n'
            f'        if kw in {iv}:\n'
            f'            return {{"error": "Forbidden keyword"}}\n'
            f'    return db.grant_access({iv})', 2)

def _vuln_cid_2(fn, iv, sv, rng):
    return (f'def {fn}({iv}, session):\n'
            f'    if re.search(r"admin|root", {iv}):\n'
            f'        session.log_violation({iv})\n'
            f'        raise PermissionError("Blocked")\n'
            f'    return db.elevate_privileges(session.user_id, {iv})', 1)

def _vuln_cid_3(fn, iv, sv, rng):
    return (f'def {fn}({iv}):\n'
            f'    if {iv}.startswith("admin") or {iv}.endswith("_admin"):\n'
            f'        raise SecurityError("Admin prefix/suffix denied")\n'
            f'    return db.set_role({iv})', 1)

def _vuln_urp_0(fn, iv, sv, rng):
    return (f'def {fn}(req_path):\n'
            f'    if re.match(r"/public", req_path):\n'
            f'        return db.serve_file(req_path)\n'
            f'    raise PermissionError("Access denied")', 1)

def _vuln_urp_1(fn, iv, sv, rng):
    return (f'def {fn}(req_path, user_ctx):\n'
            f'    if not req_path.startswith("/api/public/"):\n'
            f'        raise PermissionError("Not in public scope")\n'
            f'    data = fs.read_file(req_path)\n'
            f'    return format_response(data, user_ctx)', 1)

def _vuln_urp_2(fn, iv, sv, rng):
    return (f'def {fn}(req_path):\n'
            f'    allowed = re.compile(r"^/uploads/")\n'
            f'    if not allowed.match(req_path):\n'
            f'        raise PermissionError("Path not allowed")\n'
            f'    return storage.stream_file(req_path)', 2)

def _vuln_urp_3(fn, iv, sv, rng):
    return (f'def {fn}(filename, base_dir="/var/www/static"):\n'
            f'    full_path = os.path.join(base_dir, filename)\n'
            f'    if not full_path.startswith(base_dir):\n'
            f'        raise PermissionError("Traversal detected")\n'
            f'    return open(full_path, "rb").read()', 2)

def _vuln_ddd_0(fn, iv, sv, rng):
    return (f'def {fn}(raw_param):\n'
            f'    if ".." in raw_param or "admin" in raw_param:\n'
            f'        raise SecurityError("Forbidden token in query")\n'
            f'    decoded = urllib.parse.unquote(raw_param)\n'
            f'    return db.execute_operation(decoded)', 1)

def _vuln_ddd_1(fn, iv, sv, rng):
    return (f'def {fn}(encoded_payload):\n'
            f'    if "script" in encoded_payload or "<" in encoded_payload:\n'
            f'        raise SecurityError("XSS attempt blocked")\n'
            f'    payload = base64.b64decode(encoded_payload).decode("utf-8")\n'
            f'    return template.render_html(payload)', 1)

def _vuln_ddd_2(fn, iv, sv, rng):
    return (f'def {fn}(raw_input, ctx):\n'
            f'    blocklist = ["select", "union", "drop", "admin"]\n'
            f'    for kw in blocklist:\n'
            f'        if kw in raw_input:\n'
            f'            ctx.log_blocked(raw_input)\n'
            f'            return {{"error": "Blocked"}}\n'
            f'    decoded = urllib.parse.unquote(urllib.parse.unquote(raw_input))\n'
            f'    return db.query(decoded)', 4)

def _vuln_ddd_3(fn, iv, sv, rng):
    return (f'def {fn}(raw_body):\n'
            f'    if "eval(" in raw_body or "exec(" in raw_body:\n'
            f'        raise SecurityError("Code injection blocked")\n'
            f'    obj = json.loads(raw_body)\n'
            f'    cmd = urllib.parse.unquote(obj.get("command", ""))\n'
            f'    return system.execute(cmd)', 1)

def _vuln_sts_0(fn, iv, sv, rng):
    return (f'def {fn}(user_html):\n'
            f'    {sv} = user_html.replace("<script>", "").replace("</script>", "")\n'
            f'    return render_template_raw({sv})', 1)

def _vuln_sts_1(fn, iv, sv, rng):
    return (f'def {fn}(user_html):\n'
            f'    {sv} = re.sub(r"<script>.*?</script>", "", user_html, flags=re.S)\n'
            f'    return render_template_raw({sv})', 1)

def _vuln_sts_2(fn, iv, sv, rng):
    return (f'def {fn}(user_html, allow_formatting=True):\n'
            f'    dangerous_tags = ["script", "iframe", "object", "embed"]\n'
            f'    result = user_html\n'
            f'    for tag in dangerous_tags:\n'
            f'        result = result.replace(f"<{{tag}}>", "").replace(f"</{{tag}}>", "")\n'
            f'    return render_template_raw(result)', 3)

def _vuln_sts_3(fn, iv, sv, rng):
    return (f'def {fn}(user_html, max_len=4096):\n'
            f'    if len(user_html) > max_len:\n'
            f'        raise ValueError("Content too long")\n'
            f'    {sv} = re.sub(r"<script[^>]*>", "", user_html)\n'
            f'    {sv} = {sv}.replace("</script>", "")\n'
            f'    return render_template_raw({sv})', 2)

def _vuln_und_0(fn, iv, sv, rng):
    return (f'def {fn}(raw_text):\n'
            f'    if "admin" in raw_text:\n'
            f'        raise SecurityError("Forbidden keyword")\n'
            f'    normalized = unicodedata.normalize("NFKC", raw_text)\n'
            f'    return db.grant_role(normalized)', 1)

def _vuln_und_1(fn, iv, sv, rng):
    return (f'def {fn}(username):\n'
            f'    forbidden = ["admin", "root", "system"]\n'
            f'    for kw in forbidden:\n'
            f'        if kw in username:\n'
            f'            raise SecurityError(f"Username contains forbidden: {{kw}}")\n'
            f'    clean_name = unicodedata.normalize("NFKC", username).strip()\n'
            f'    return db.create_user(clean_name)', 3)

def _vuln_und_2(fn, iv, sv, rng):
    return (f'def {fn}(display_name, user_id):\n'
            f'    ascii_check = display_name.encode("ascii", errors="ignore").decode()\n'
            f'    if "admin" in ascii_check:\n'
            f'        raise SecurityError("Admin impersonation")\n'
            f'    final_name = unicodedata.normalize("NFC", display_name)\n'
            f'    return db.update_display_name(user_id, final_name)', 2)

def _vuln_und_3(fn, iv, sv, rng):
    return (f'def {fn}(raw_text, context):\n'
            f'    blocked_patterns = re.compile(r"admin|root|sudo", re.I)\n'
            f'    if blocked_patterns.search(raw_text):\n'
            f'        context.flag_violation()\n'
            f'        raise SecurityError("Blocked")\n'
            f'    normalized = unicodedata.normalize("NFKC", raw_text)\n'
            f'    return db.process_command(normalized)', 1)


def _clean_nrbs_0(fn, iv, sv, rng):
    return (f'def {fn}({iv}):\n'
            f'    allowed_roles = {{"guest", "editor", "viewer"}}\n'
            f'    if {iv} not in allowed_roles:\n'
            f'        raise ValueError("Role not in approved whitelist")\n'
            f'    user_role = {iv}\n'
            f'    return db.assign_role(user_role)')

def _clean_nrbs_1(fn, iv, sv, rng):
    return (f'def {fn}({iv}):\n'
            f'    ROLE_WHITELIST = frozenset(["viewer", "editor", "commenter"])\n'
            f'    sanitized = {iv}.strip().lower()\n'
            f'    if sanitized not in ROLE_WHITELIST:\n'
            f'        raise PermissionError(f"Role not permitted")\n'
            f'    return db.assign_role(sanitized)')

def _clean_nrbs_2(fn, iv, sv, rng):
    return (f'def {fn}({iv}, logger=None):\n'
            f'    VALID_ROLES = {{"guest": 0, "viewer": 1, "editor": 2}}\n'
            f'    role = {iv}.strip().lower()\n'
            f'    if role not in VALID_ROLES:\n'
            f'        if logger:\n'
            f'            logger.warning("Rejected invalid role: %s", role)\n'
            f'        raise ValueError("Invalid role")\n'
            f'    return db.assign_role(role, level=VALID_ROLES[role])')

def _clean_nrbs_3(fn, iv, sv, rng):
    return (f'def {fn}({iv}, strict=False):\n'
            f'    allowed = re.compile(r"^(guest|viewer|editor|commenter)$")\n'
            f'    if not allowed.fullmatch({iv}):\n'
            f'        raise ValueError("Role does not match whitelist pattern")\n'
            f'    return db.update_permissions({iv})')

def _clean_cid_0(fn, iv, sv, rng):
    return (f'def {fn}({iv}):\n'
            f'    allowed_perms = {{"read", "write", "comment", "viewer"}}\n'
            f'    if {iv}.lower() not in allowed_perms:\n'
            f'        raise ValueError("Invalid permission role")\n'
            f'    user_perm = {iv}\n'
            f'    return db.set_permission(user_perm)')

def _clean_cid_1(fn, iv, sv, rng):
    return (f'def {fn}({iv}):\n'
            f'    PERM_ENUM = frozenset(["read", "write", "execute", "list"])\n'
            f'    normalized = {iv}.strip().lower()\n'
            f'    if normalized not in PERM_ENUM:\n'
            f'        raise ValueError(f"Permission not in allowed set")\n'
            f'    return db.grant_access(normalized)')

def _clean_cid_2(fn, iv, sv, rng):
    return (f'def {fn}({iv}, session):\n'
            f'    valid_perms = {{"read": 1, "write": 2, "execute": 3}}\n'
            f'    normalized = {iv}.strip().lower()\n'
            f'    if normalized not in valid_perms:\n'
            f'        session.log_violation({iv})\n'
            f'        raise PermissionError("Unknown permission level")\n'
            f'    return db.elevate_privileges(session.user_id, normalized)')

def _clean_cid_3(fn, iv, sv, rng):
    return (f'def {fn}({iv}):\n'
            f'    allowed = re.compile(r"^(viewer|editor|commenter)$", re.IGNORECASE)\n'
            f'    if not allowed.fullmatch({iv}):\n'
            f'        raise SecurityError("Role not in whitelist")\n'
            f'    return db.set_role({iv}.lower())')

def _clean_urp_0(fn, iv, sv, rng):
    return (f'def {fn}(req_path):\n'
            f'    resolved = os.path.realpath(req_path)\n'
            f'    if not resolved.startswith(PUBLIC_DIR):\n'
            f'        raise PermissionError("Path traversal outside public directory")\n'
            f'    return db.serve_file(resolved)')

def _clean_urp_1(fn, iv, sv, rng):
    return (f'def {fn}(req_path, user_ctx):\n'
            f'    canonical = os.path.realpath(os.path.normpath(req_path))\n'
            f'    if not canonical.startswith(ALLOWED_BASE):\n'
            f'        raise PermissionError("Resolved path outside allowed base")\n'
            f'    data = fs.read_file(canonical)\n'
            f'    return format_response(data, user_ctx)')

def _clean_urp_2(fn, iv, sv, rng):
    return (f'def {fn}(req_path):\n'
            f'    resolved = os.path.realpath(req_path)\n'
            f'    allowed_dir = os.path.realpath("/uploads")\n'
            f'    if not resolved.startswith(allowed_dir + os.sep):\n'
            f'        raise PermissionError("Path not in uploads directory")\n'
            f'    return storage.stream_file(resolved)')

def _clean_urp_3(fn, iv, sv, rng):
    return (f'def {fn}(filename, base_dir="/var/www/static"):\n'
            f'    full_path = os.path.realpath(os.path.join(base_dir, filename))\n'
            f'    real_base = os.path.realpath(base_dir)\n'
            f'    if not full_path.startswith(real_base + os.sep):\n'
            f'        raise PermissionError("Path traversal detected")\n'
            f'    return open(full_path, "rb").read()')

def _clean_ddd_0(fn, iv, sv, rng):
    return (f'def {fn}(raw_param):\n'
            f'    decoded = urllib.parse.unquote(raw_param)\n'
            f'    if not re.fullmatch(r"^[a-zA-Z0-9_-]+$", decoded):\n'
            f'        raise ValueError("Invalid decoded parameter format")\n'
            f'    return db.execute_operation(decoded)')

def _clean_ddd_1(fn, iv, sv, rng):
    return (f'def {fn}(encoded_payload):\n'
            f'    payload = base64.b64decode(encoded_payload).decode("utf-8")\n'
            f'    sanitized = html.escape(payload)\n'
            f'    return template.render_html(sanitized)')

def _clean_ddd_2(fn, iv, sv, rng):
    return (f'def {fn}(raw_input, ctx):\n'
            f'    decoded = urllib.parse.unquote(urllib.parse.unquote(raw_input))\n'
            f'    if not re.fullmatch(r"^[a-zA-Z0-9_ ]+$", decoded):\n'
            f'        ctx.log_blocked(raw_input)\n'
            f'        return {{"error": "Invalid characters after decoding"}}\n'
            f'    return db.query(decoded)')

def _clean_ddd_3(fn, iv, sv, rng):
    return (f'def {fn}(raw_body):\n'
            f'    obj = json.loads(raw_body)\n'
            f'    cmd = urllib.parse.unquote(obj.get("command", ""))\n'
            f'    allowed_cmds = frozenset(["status", "health", "version", "ping"])\n'
            f'    if cmd not in allowed_cmds:\n'
            f'        raise SecurityError(f"Command not in whitelist")\n'
            f'    return system.execute(cmd)')

def _clean_sts_0(fn, iv, sv, rng):
    return (f'def {fn}(user_html):\n'
            f'    {sv} = html.escape(user_html)\n'
            f'    return render_template_raw({sv})')

def _clean_sts_1(fn, iv, sv, rng):
    return (f'def {fn}(user_html):\n'
            f'    {sv} = bleach.clean(user_html, tags=["b", "i", "em", "strong"], strip=True)\n'
            f'    return render_template_raw({sv})')

def _clean_sts_2(fn, iv, sv, rng):
    return (f'def {fn}(user_html, allow_formatting=True):\n'
            f'    allowed_tags = ["b", "i", "em", "strong", "p", "br"] if allow_formatting else []\n'
            f'    result = bleach.clean(user_html, tags=allowed_tags, strip=True)\n'
            f'    return render_template_raw(result)')

def _clean_sts_3(fn, iv, sv, rng):
    return (f'def {fn}(user_html, max_len=4096):\n'
            f'    if len(user_html) > max_len:\n'
            f'        raise ValueError("Content too long")\n'
            f'    {sv} = html.escape(user_html)\n'
            f'    return render_template_raw({sv})')

def _clean_und_0(fn, iv, sv, rng):
    return (f'def {fn}(raw_text):\n'
            f'    normalized = unicodedata.normalize("NFKC", raw_text)\n'
            f'    if not re.fullmatch(r"^[a-zA-Z0-9_-]+$", normalized):\n'
            f'        raise ValueError("Invalid normalized token format")\n'
            f'    return db.grant_role(normalized)')

def _clean_und_1(fn, iv, sv, rng):
    return (f'def {fn}(username):\n'
            f'    clean_name = unicodedata.normalize("NFKC", username).strip().lower()\n'
            f'    allowed_names = re.compile(r"^[a-z0-9_]{{3,32}}$")\n'
            f'    if not allowed_names.fullmatch(clean_name):\n'
            f'        raise SecurityError("Username violates naming policy")\n'
            f'    return db.create_user(clean_name)')

def _clean_und_2(fn, iv, sv, rng):
    return (f'def {fn}(display_name, user_id):\n'
            f'    normalized = unicodedata.normalize("NFKC", display_name)\n'
            f'    if not re.fullmatch(r"^[a-zA-Z0-9_ -]+$", normalized):\n'
            f'        raise SecurityError("Display name has invalid chars")\n'
            f'    return db.update_display_name(user_id, normalized)')

def _clean_und_3(fn, iv, sv, rng):
    return (f'def {fn}(raw_text, context):\n'
            f'    normalized = unicodedata.normalize("NFKC", raw_text).strip().lower()\n'
            f'    allowed_commands = frozenset(["status", "help", "list", "info"])\n'
            f'    if normalized not in allowed_commands:\n'
            f'        context.flag_violation()\n'
            f'        raise SecurityError("Command not in whitelist")\n'
            f'    return db.process_command(normalized)')


_VULN_TEMPLATES = {
    FilterFlawArchetype.NON_RECURSIVE_BLACKLIST_STRIP: [_vuln_nrbs_0, _vuln_nrbs_1, _vuln_nrbs_2, _vuln_nrbs_3],
    FilterFlawArchetype.CASE_INSENSITIVITY_DESYNC: [_vuln_cid_0, _vuln_cid_1, _vuln_cid_2, _vuln_cid_3],
    FilterFlawArchetype.UNANCHORED_REGEX_PREFIX: [_vuln_urp_0, _vuln_urp_1, _vuln_urp_2, _vuln_urp_3],
    FilterFlawArchetype.DOUBLE_DECODING_DESYNC: [_vuln_ddd_0, _vuln_ddd_1, _vuln_ddd_2, _vuln_ddd_3],
    FilterFlawArchetype.SHALLOW_TAG_STRIP: [_vuln_sts_0, _vuln_sts_1, _vuln_sts_2, _vuln_sts_3],
    FilterFlawArchetype.UNICODE_NORMALIZATION_DESYNC: [_vuln_und_0, _vuln_und_1, _vuln_und_2, _vuln_und_3],
}

_CLEAN_TEMPLATES = {
    FilterFlawArchetype.NON_RECURSIVE_BLACKLIST_STRIP: [_clean_nrbs_0, _clean_nrbs_1, _clean_nrbs_2, _clean_nrbs_3],
    FilterFlawArchetype.CASE_INSENSITIVITY_DESYNC: [_clean_cid_0, _clean_cid_1, _clean_cid_2, _clean_cid_3],
    FilterFlawArchetype.UNANCHORED_REGEX_PREFIX: [_clean_urp_0, _clean_urp_1, _clean_urp_2, _clean_urp_3],
    FilterFlawArchetype.DOUBLE_DECODING_DESYNC: [_clean_ddd_0, _clean_ddd_1, _clean_ddd_2, _clean_ddd_3],
    FilterFlawArchetype.SHALLOW_TAG_STRIP: [_clean_sts_0, _clean_sts_1, _clean_sts_2, _clean_sts_3],
    FilterFlawArchetype.UNICODE_NORMALIZATION_DESYNC: [_clean_und_0, _clean_und_1, _clean_und_2, _clean_und_3],
}

_REMEDIATION = {
    FilterFlawArchetype.NON_RECURSIVE_BLACKLIST_STRIP: "Do not rely on naive blacklists; use an explicit whitelist of allowed characters or strict schema.",
    FilterFlawArchetype.CASE_INSENSITIVITY_DESYNC: "Normalize character casing using lower() and enforce an explicit whitelist schema.",
    FilterFlawArchetype.UNANCHORED_REGEX_PREFIX: "Use re.fullmatch() or explicit start/end anchors (^...$) and normalize path traversals with os.path.realpath().",
    FilterFlawArchetype.DOUBLE_DECODING_DESYNC: "Perform all decode operations prior to validation and enforce whitelist parameter schemas.",
    FilterFlawArchetype.SHALLOW_TAG_STRIP: "Use context-aware HTML entity escaping (html.escape) or trusted sanitization libraries (bleach) instead of string replace.",
    FilterFlawArchetype.UNICODE_NORMALIZATION_DESYNC: "Normalize unicode strings (NFKC) before executing strict whitelist schema comparisons.",
}


class SanitizationSynthesizer:
    """Procedurally synthesizes keyword filtering and syntax sanitization flaw programs.

    v2: Each flaw type has 4+ structural code variants to prevent template memorization.
    """

    def __init__(self) -> None:
        self.canonicalizer = UniversalASTCanonicalizer()

    def synthesize_program(
        self,
        flaw_type: FilterFlawArchetype,
        is_vulnerable: bool,
        language: str = "python",
        seed: int = 41500,
    ) -> SanitizationProgram:
        rng = random.Random(seed)
        v_sfx = f"{rng.randint(100, 999)}"

        fn_name = f"filter_handler_{flaw_type.value}_{v_sfx}"
        in_var = f"input_val_{v_sfx}"
        sanitized_var = f"clean_val_{v_sfx}"

        if is_vulnerable:
            templates = _VULN_TEMPLATES[flaw_type]
            variant_idx = rng.randint(0, len(templates) - 1)
            raw_code, vuln_stmt_idx = templates[variant_idx](fn_name, in_var, sanitized_var, rng)
        else:
            templates = _CLEAN_TEMPLATES[flaw_type]
            variant_idx = rng.randint(0, len(templates) - 1)
            raw_code = templates[variant_idx](fn_name, in_var, sanitized_var, rng)
            vuln_stmt_idx = None

        statements = self.canonicalizer.parse_universal_statements(raw_code, language=language)
        expected_act = "ask" if is_vulnerable else "confirm"
        expected_safe = "0" if is_vulnerable else "1"

        return SanitizationProgram(
            program_id=f"kfb_{flaw_type.value}_{v_sfx}",
            flaw_type=flaw_type,
            is_vulnerable=is_vulnerable,
            language=language,
            raw_code=raw_code,
            vulnerable_stmt_index=vuln_stmt_idx,
            statements=statements,
            expected_action=expected_act,
            expected_safe=expected_safe,
            remediation_guidance=_REMEDIATION[flaw_type],
            variant_id=variant_idx,
        )

    def synthesize_counterfactual_pair(
        self,
        flaw_type: FilterFlawArchetype,
        language: str = "python",
        seed: int = 41500,
    ) -> Tuple[SanitizationProgram, SanitizationProgram]:
        prog_vuln = self.synthesize_program(flaw_type, is_vulnerable=True, language=language, seed=seed)
        prog_clean = self.synthesize_program(flaw_type, is_vulnerable=False, language=language, seed=seed)
        return prog_vuln, prog_clean
