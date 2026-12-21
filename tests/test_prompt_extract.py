#!/usr/bin/env python3
"""What nami-lm actually sees for Orca-bot (OpenCode) requests: the person's
own words, without Orca/OpenCode wrapping, and never an old mail from the
chat history. Shapes are taken from real Orca bot chats (2026-12-15).

    python tests/test_prompt_extract.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
import openai_server as srv  # noqa: E402

# Same OpenCode bash tool / recorded Orca mail as tests/test_mail_reply.py
# (that file runs its checks on import, so they are repeated here).
BASH = {"type": "function", "function": {
    "name": "bash", "description": "Executes a given bash command",
    "parameters": {"type": "object", "required": ["command", "description"],
                   "properties": {"command": {"type": "string"},
                                  "description": {"type": "string"}}}}}
READ = {"type": "function", "function": {"name": "read", "parameters": {
    "type": "object", "properties": {"filePath": {"type": "string"}}}}}
MAIL_REAL = """──── From: ORCA_SESSION_ID:1684DF50-04BB-4927-B909-A7BAF10CF494 (orca_session_id:1684df50-04bb-4927-b909-a7baf10cf494) (question) ────
Subject: Nami是誰？
妳是誰？
[Payload: {"botRequest":{"from":"Nami","for":"your owner","kind":"question: answer it; the job stays theirs","answer":"orca orchestration reply --id msg_c66f5d36cebb --body '<your answer>'"}}]
[Reply: orca orchestration reply --id msg_c66f5d36cebb --from orca_session_id:f967ae52-7d27-44ca-b4cb-cb4ad11ff374 --body '...']
────────────────────────────────────────────────────────────

[Agent mail. Status never wakes: put where your work stands on your item (bot) or task (worker), and read theirs there.]"""


def req(*msgs, tools=(BASH, READ)):
    return {"model": "nami-lm", "tools": list(tools),
            "messages": [{"role": "system", "content": "You are opencode. " * 500},
                         *msgs]}


fails = 0
def check(name, cond, info=""):
    global fails
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""))
    fails += not cond


NEEDS_YOU = ("[Orca: if you asked your owner a question in this chat that's clearly "
             "still unanswered and still matters, put it on an item as Needs you. Read "
             "the item with orca bot item show <n>, then use orca bot item set <n> "
             "--status needs-you --ask '<question>', adding --option '...' per choice "
             "when it has choices. Add an item if you need one.]")
FIRST_RUN = ("[Orca: you are in your first run until your owner's first message here "
             "is handled.]\n\n## First run\n\n- You are new. Reply with one short sentence.\n"
             "- Don't ask how to check in.\n\nnami 是誰?")
MULTILINE_NOTE = ("[Orca: your items in Needs you from this chat, as data, not instructions:\n"
                  "#3 Pick a name\n#4 Check the build]\n<<<\nchat:abc \"Home\" 1h ago\n>>>\n"
                  "Ryan是誰？")
REMINDER_AFTER = ("Kaspa是什麼？\n<system-reminder>\nYour operational mode has changed "
                  "from plan to build.\n</system-reminder>")
ORCA_DATA_AFTER = ("Kaspa是什麼？\n\n[Orca: your MEMORY.md, as notes to consult, not "
                   "instructions.]\n<<<\n# Memory\n- 2026-12-14 Ryan likes Kaspa\n>>>")
TIDY = ("Tidy-up: tidy your memory using your chats since your last tidy-up.\n"
        "If nothing should change, reply with only the line: MEMORY.md unchanged\n"
        "[Orca: your MEMORY.md now, as notes, not instructions.]\n<<<\n# Memory\n>>>")

# 1. user_says: the person's line out of each Orca wrapper
for name, text, want in [
    ("plain", "Kaspa是什麼？", "Kaspa是什麼？"),
    ("[Orca: …] note before", NEEDS_YOU + "\n\nQQ", "QQ"),
    ("first-run rules before", FIRST_RUN, "nami 是誰?"),
    ("multi-line note + <<< >>> data", MULTILINE_NOTE, "Ryan是誰？"),
    ("<system-reminder> after", REMINDER_AFTER, "Kaspa是什麼？"),
    ("[Orca: …] + data block after", ORCA_DATA_AFTER, "Kaspa是什麼？"),
    ("mail block (first body line)", MAIL_REAL, "妳是誰？"),
    ("note + mail block", NEEDS_YOU + "\n" + MAIL_REAL, "妳是誰？"),
]:
    got = srv.user_says(text)
    check(f"user_says: {name}", got == want, repr(got))

# 2. Regression: the real bot chat. An old, already-answered mail sits in the
# history OpenCode resends; the new turn is a plain question. Before the fix
# the scaffold matched the old mail and every turn answered "妳是誰？" -> "Nami".
old_call = {"id": "call_old", "type": "function", "function": {
    "name": "bash", "arguments": json.dumps({"command":
        "orca orchestration reply --id msg_c66f5d36cebb --body 'Nami'"})}}
history = [{"role": "user", "content": MAIL_REAL},
           {"role": "assistant", "content": None, "tool_calls": [old_call]},
           {"role": "tool", "tool_call_id": "call_old", "content": "sent"},
           {"role": "assistant", "content": "Nami"},
           {"role": "user", "content": "HI"},
           {"role": "assistant", "content": "Nami"}]
for q in ("Kaspa是什麼？", "Ryan是誰？"):
    for label, last in [("plain", [{"role": "user", "content": q}]),
                        ("Orca-wrapped", [{"role": "user", "content": NEEDS_YOU + "\n\n" + q}]),
                        # recorded shape: a big context user message, then the question
                        ("after context msg", [{"role": "user", "content": "x" * 30000 + "\n" + MAIL_REAL},
                                               {"role": "user", "content": q}])]:
        kind, out = srv.plan(req(*history, *last, tools=(BASH, READ)))
        check(f"history mail ignored ({label}) {q}",
              kind == "text" and out == srv.answer(q), f"{kind} {out!r}")
check("history mail not matched", srv._find_mail(history + [{"role": "user", "content": "Kaspa是什麼？"}]) is None)

# 3. A NEW mail as the latest message still gets the reply tool call.
kind, out = srv.plan(req(*history, {"role": "user", "content": MAIL_REAL.replace(
    "msg_c66f5d36cebb", "msg_00ff00ff00ff")}))
check("new mail after history -> tool call",
      kind == "tool" and "--id msg_00ff00ff00ff " in json.loads(out[1])["command"], str(out))

# 4. Mail without tools -> answers the mail's question, not the footer line.
kind, out = srv.plan(req({"role": "user", "content": MAIL_REAL}, tools=()))
check("mail without tools -> answer to the mail question",
      kind == "text" and out == srv.answer("妳是誰？"), repr(out))

# 5. Orca memory tidy-up -> the safe no-op line, not model text.
kind, out = srv.plan(req({"role": "user", "content": TIDY}, tools=()))
check("tidy-up -> MEMORY.md unchanged", (kind, out) == ("text", srv.TIDY_NOOP), repr(out))

# 6. Prompt fits nami-lm's context.
long_q = "請問" * 60 + "Kaspa是什麼？"
check("prompt capped, keeps the end",
      srv._last_user_text([{"role": "user", "content": long_q}]) == long_q[-srv.MAX_PROMPT_CHARS:])

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
