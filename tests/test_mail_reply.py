#!/usr/bin/env python3
"""Mail-reply scaffold in openai_server.py, against recorded OpenCode-style
requests. Runs on the live checkpoint; no network, no server.

    python tests/test_mail_reply.py
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")
import openai_server as srv  # noqa: E402

# OpenCode v2.x bash tool schema (trimmed descriptions)
BASH = {"type": "function", "function": {
    "name": "bash", "description": "Executes a given bash command",
    "parameters": {"type": "object", "required": ["command", "description"],
                   "properties": {"command": {"type": "string"},
                                  "timeout": {"type": "number"},
                                  "workdir": {"type": "string"},
                                  "description": {"type": "string"}}}}}
READ = {"type": "function", "function": {"name": "read", "parameters": {
    "type": "object", "properties": {"filePath": {"type": "string"}}}}}
MAIL = """<system-reminder>You are a bot. Answer mail.</system-reminder>
──── From: ORCA_SESSION_ID:1684DF50 (orca_session_id:1684df50) (question) ────
Subject: quick question
Nami 是誰？
[Reply: orca orchestration reply --id msg_0123abcd --body '...']
────────────────────────────────────────────────────────────
[Agent mail. Status never wakes: ...]"""


def req(*msgs, tools=(BASH, READ), stream=False):
    return {"model": "nami-lm", "stream": stream, "tools": list(tools),
            "messages": [{"role": "system", "content": "You are opencode. " * 500},
                         *msgs]}


def bash_roundtrip(command):
    """What the shell would actually pass as --body."""
    probe = command.replace("orca orchestration reply --id msg_0123abcd --body ",
                            "printf %s ", 1)
    return subprocess.run(["bash", "-c", probe], capture_output=True,
                          text=True, encoding="utf-8").stdout


fails = 0
def check(name, cond, info=""):
    global fails
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""))
    fails += not cond


# 1. mail + tools -> exactly one bash tool call with the reply command
kind, (name, args) = srv.plan(req({"role": "user", "content": [{"type": "text", "text": MAIL}]}))
a = json.loads(args)
check("tool call emitted", kind == "tool" and name == "bash", f"{kind} {name}")
check("command shape", a["command"].startswith("orca orchestration reply --id msg_0123abcd --body '"), a["command"])
check("description filled", bool(a.get("description")))
expected = srv.answer("Nami 是誰？")
check("body is the nami-lm answer", bash_roundtrip(a["command"]) == expected,
      bash_roundtrip(a["command"]))

# 2. tool result back -> plain final message, no tool call
call = {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": args}}
kind2, text2 = srv.plan(req({"role": "user", "content": MAIL},
                            {"role": "assistant", "content": None, "tool_calls": [call]},
                            {"role": "tool", "tool_call_id": "call_1", "content": "messageId=msg_9"}))
check("final message after tool result", kind2 == "text" and text2 == expected, text2)

# 3. quoting: quotes, newlines, control chars, $(), length cap
q = srv.shell_quote("it's \"x\" $(rm -rf ~) `id`\n\tline2\x07" + "長" * 1000)
out = subprocess.run(["bash", "-c", "printf %s " + q], capture_output=True,
                     text=True, encoding="utf-8").stdout
check("quote round-trip", out.startswith("it's \"x\" $(rm -rf ~) `id` line2"), out[:40])
check("length capped", len(out) <= srv.MAX_REPLY_CHARS, str(len(out)))
check("no newline/control", all(ord(c) >= 32 for c in out))

# 4. no tools -> plain answer; flag off -> plain answer; non-shell tools -> plain
check("no tools -> text", srv.plan(req({"role": "user", "content": MAIL}, tools=()))[0] == "text")
check("only non-shell tools -> text", srv.plan(req({"role": "user", "content": MAIL}, tools=(READ,)))[0] == "text")
srv.MAIL_REPLY = False
check("NAMI_MAIL_REPLY=0 -> text", srv.plan(req({"role": "user", "content": MAIL}))[0] == "text")
srv.MAIL_REPLY = True
check("plain question with tools -> text",
      srv.plan(req({"role": "user", "content": "Ryan是誰？"}))[0] == "text")

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
