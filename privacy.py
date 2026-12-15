"""Rows that must never be trained on or served (2026-12-16).

synthesize_qa.py builds the corpus from memory files, and some of those
rows point at private files ("Ryan 的生日？ → 答案在 .secrets/ryan-auth.json")
or carry personal data. is_private() is checked by everything that reads
data/phase0_qa.jsonl (synthesize_qa, train, train_bpe, eval, web_chat), so
an old corpus copy (runs/*/phase0_qa.jsonl) cannot bring such a row back.
"""
import re

PRIVATE = re.compile(
    r"\.?secrets[/\\.]"                 # .secrets/xxx.json, secrets/ paths
    r"|[\w-]+-auth\.json"               # *-auth.json credential files
    r"|kaspa(?:test)?:q[0-9a-z]{20,}"   # wallet addresses
    r"|Ryan\s*(?:的)?\s*(?:生日|出生|住|家住|地址|電話|手機號|身分證|密碼|帳號)",
    re.IGNORECASE)


def is_private(*texts) -> bool:
    """True if any of the strings references a private file or personal fact."""
    return any(isinstance(t, str) and PRIVATE.search(t) for t in texts)


def row_is_private(d: dict) -> bool:
    """A corpus row ({"q","a"} or {"text"})."""
    return is_private(d.get("q"), d.get("a"), d.get("text"))
