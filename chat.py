#!/usr/bin/env python3
"""
Talk to nami-lm from a terminal: one-shot for bots, or an interactive REPL.

    python chat.py --prompt "Nami 是誰？"      # one-shot: prints only the reply
    echo "Ryan是誰？" | python chat.py         # one-shot, prompt from stdin
    python chat.py                             # interactive REPL (/exit to quit)

nami-lm.cmd / ./nami-lm at the repo root wrap this with the workspace venv.

Loads the best checkpoint (runs/best/ from nightly.py, else the repo root;
override with $NAMI_MODEL_DIR), runs the same serving pipeline as web_chat.py
(normalize → pick spaced/unspaced form → generate → trim). One-shot prints the
reply as UTF-8 on stdout and nothing else; diagnostics go to stderr.
Exit 1 if there is no checkpoint, 2 on an empty prompt.

nami-lm is a single-turn Q&A model (multi-turn context measured worse, see
journal), so the REPL keeps the last few turns for /history but each question
is answered on its own.
"""
import argparse
import contextlib
import sys
from collections import deque

HISTORY_TURNS = 8
HELP = "commands: /history  /clear  /help  /exit"


def _load():
    """Import the serving pipeline with stdout kept clean."""
    with contextlib.redirect_stdout(sys.stderr):
        import web_chat
        if not (web_chat.MODEL_DIR / "model_weights.json").exists():
            print(f"no checkpoint in {web_chat.MODEL_DIR}: run nightly.py "
                  "or train.py first", file=sys.stderr)
            return None
        web_chat._load_model()
    return web_chat


def reply(web_chat, prompt: str) -> str:
    with contextlib.redirect_stdout(sys.stderr):
        # leading 「？」 is an artifact of the chained dialogue chunks
        return web_chat.chat(prompt).lstrip("？? ")


def repl(web_chat) -> int:
    history: deque = deque(maxlen=HISTORY_TURNS)
    print(f"🌊 nami-lm ({web_chat.MODEL_DIR}) — {HELP}")
    while True:
        try:
            q = input("❓ ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        cmd = q.lower()
        if cmd in ("/exit", "/quit", "/q", "exit", "quit"):
            return 0
        if cmd == "/help":
            print(HELP)
            continue
        if cmd == "/clear":
            history.clear()
            print("(history cleared)")
            continue
        if cmd == "/history":
            for hq, ha in history:
                print(f"  ❓ {hq}\n  🌊 {ha}")
            if not history:
                print("(empty)")
            continue
        a = reply(web_chat, q)
        history.append((q, a))
        print(f"🌊 {a}\n", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Chat with nami-lm (REPL, or one-shot with -p / stdin).")
    ap.add_argument("--prompt", "-p", help="one-shot question; prints only the reply")
    ap.add_argument("--interactive", "-i", action="store_true",
                    help="force the REPL (Git Bash/mintty stdin is not a tty)")
    args = ap.parse_args()
    # Windows consoles default to cp950/cp1252: force UTF-8 everywhere (the
    # model code prints emoji to stderr, which would otherwise raise).
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")  # pyright: ignore[reportAttributeAccessIssue]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]

    interactive = args.prompt is None and (args.interactive or sys.stdin.isatty())
    if not interactive:
        prompt = (args.prompt if args.prompt is not None
                  else sys.stdin.read()).strip()
        if not prompt:
            print("usage: chat.py --prompt <text>", file=sys.stderr)
            return 2
    web_chat = _load()
    if web_chat is None:
        return 1
    if interactive:
        return repl(web_chat)
    sys.stdout.write(reply(web_chat, prompt) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
