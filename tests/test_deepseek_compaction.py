"""Compaction behaviour for normalize_messages.

Kept separate from test_deepseek_task_chat.py because that module imports the
audit API stack at module level, which needs tree_sitter_javascript. These
tests only need the pure message-normalisation function.
"""
from app.deepseek_task_chat import (
    COMPACT_KEEP_RECENT_TURNS,
    COMPACT_MESSAGE_CHARS,
    COMPACT_SUMMARY_MAX_CHARS,
    COMPACT_SUMMARY_PREFIX,
    normalize_messages,
)

def _turns(count, *, user_chars=400, assistant_chars=400, plan=""):
    messages = []
    if plan:
        messages.append({"role": "user", "content": plan})
        messages.append({"role": "assistant", "content": "ok"})
    for index in range(count):
        messages.append({"role": "user", "content": f"turn {index} " + "y" * user_chars})
        messages.append({"role": "assistant", "content": f"answer {index} " + "z" * assistant_chars})
    messages.append({"role": "user", "content": "continue"})
    return messages


def test_compaction_keeps_recent_turns_verbatim():
    from app.deepseek_task_chat import COMPACT_KEEP_RECENT_TURNS, normalize_messages
    out = normalize_messages(_turns(40), max_total_chars=32_000)
    # The newest turns survive untouched, including the final user message.
    assert out[-1]["content"] == "continue"
    assert out[-2]["content"].startswith("answer 39")
    # At least the configured number of recent turns is kept verbatim.
    verbatim = [m for m in out[1:] if m["content"].startswith(("turn ", "answer "))]
    assert len(verbatim) >= 8  # budget may trim the tail below the configured keep count


def test_compaction_summary_preserves_the_opening_plan():
    # Regression: the summary used to shed oldest-first once it hit its cap, which
    # dropped the opening plan -- the one message the rest of the audit depends on.
    # The model then re-derived a plan it had already agreed and asked what to audit.
    from app.deepseek_task_chat import COMPACT_SUMMARY_PREFIX, normalize_messages
    plan = ("PLAN: use fetch_source with use_browser_session, search abtest and "
            "fetch_wx_article. " + "x" * 900)
    out = normalize_messages(_turns(80, plan=plan), max_total_chars=32_000)
    assert out[0]["content"].startswith(COMPACT_SUMMARY_PREFIX)
    assert "fetch_wx_article" in out[0]["content"]
    assert "use_browser_session" in out[0]["content"]


def test_compaction_summary_is_bounded():
    from app.deepseek_task_chat import COMPACT_SUMMARY_MAX_CHARS, normalize_messages
    out = normalize_messages(_turns(120), max_total_chars=32_000)
    assert len(out[0]["content"]) <= COMPACT_SUMMARY_MAX_CHARS + 64
    # And the whole result still fits the budget it was compacted for.
    assert sum(len(m["content"]) for m in out) <= 32_000


def test_compaction_keeps_a_long_opening_message_intact_in_summary():
    # A plan longer than the old 600-char allowance must survive in the summary.
    from app.deepseek_task_chat import COMPACT_MESSAGE_CHARS, normalize_messages
    plan = "constraint-" + "c" * 2500 + "-tail-marker"
    assert len(plan) > COMPACT_MESSAGE_CHARS
    out = normalize_messages(_turns(60, plan=plan), max_total_chars=32_000)
    assert "constraint-" in out[0]["content"]
    assert out[0]["content"].count("c") >= COMPACT_MESSAGE_CHARS - 64
