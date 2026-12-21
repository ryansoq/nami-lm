#!/usr/bin/env python3
"""Clean a downloaded TinyStoriesAdv-zh slice into Traditional-Chinese stories.

The input is untrusted data: it is only parsed as JSON lines, never executed.
Run with python -I (isolated mode).

    python -I tools_tinystories_zh.py data/tinystories_zh/raw_*.jsonl \
        --out data/tinystories_zh/stories_zh_tw.jsonl

Per story: drop the meta_tag line and markdown headings/bold markers, convert
Simplified -> Traditional (opencc s2twp: Taiwan phrasing), drop every line
that has a character outside ALLOWED, and keep the story if at least 3 lines
and 60 characters remain. A truncated last JSON line (from a ranged download)
is skipped. Maps “”‘’ to 「」『』. Prints counts and the characters new to runs/best's vocab.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import opencc  # pyright: ignore[reportMissingImports]  (optional dep)

HERE = Path(__file__).parent

# CJK unified ideographs + ext A, CJK punctuation, fullwidth forms, the
# usual Chinese quotes/dashes/ellipsis/middle dot, ASCII digits and spaces.
ALLOWED = re.compile(
    r"^[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef"
    r"“”‘’…—–·、0-9 ]+$")
# s2twp keeps “” ‘’; Taiwan text (and our corpus) uses 「」 『』.
TW_QUOTES = str.maketrans({"“": "「", "”": "」", "‘": "『", "’": "』"})
HEADING = re.compile(r"^\s*(#+\s*|\*\*)?\s*(文章|故事|標題|标题|正文)?[:：]?\s*(\*\*)?\s*$")


def clean_story(text: str, cc) -> list[str]:
    out = []
    for line in text.split("\n"):
        if line.startswith("meta_tag:"):
            continue
        line = line.replace("**", "").strip().lstrip("#").strip()
        if not line or HEADING.match(line):
            continue
        line = cc.convert(line).translate(TW_QUOTES)
        if ALLOWED.match(line):
            out.append(line)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", default=str(HERE / "runs" / "best" / "tokenizer_vocab.json"))
    a = ap.parse_args()
    cc = opencc.OpenCC("s2twp")
    n_in = n_bad = n_keep = lines_kept = lines_dropped = chars = 0
    from collections import Counter
    charset = Counter()
    with open(a.out, "w", encoding="utf-8") as fo:
        for path in a.inputs:
            with open(path, encoding="utf-8", errors="replace") as fi:
                for raw in fi:
                    try:
                        d = json.loads(raw)
                        text = d["text"]
                    except (ValueError, KeyError, TypeError):
                        n_bad += 1
                        continue
                    n_in += 1
                    total = sum(1 for l in text.split("\n") if l.strip())
                    kept = clean_story(text, cc)
                    lines_kept += len(kept)
                    lines_dropped += max(0, total - 1 - len(kept))  # -1: meta_tag
                    body = "\n".join(kept)
                    if len(kept) < 3 or len(body) < 60:
                        continue
                    n_keep += 1
                    chars += len(body)
                    charset.update(body)
                    fo.write(json.dumps({"text": body}, ensure_ascii=False) + "\n")
    vocab = set(json.loads(Path(a.vocab).read_text(encoding="utf-8"))["vocab"])
    new = sorted(c for c in charset if c not in vocab and not c.isspace())
    print(f"stories in {n_in} (unparsable {n_bad}), kept {n_keep}")
    print(f"lines kept {lines_kept}, dropped {lines_dropped} (non-CJK chars or headings)")
    print(f"characters {chars:,}, distinct {len(charset)}")
    print(f"new vs {a.vocab} ({len(vocab)} tokens): {len(new)}")
    common = [c for c in new if charset[c] >= 20]
    print(f"  of which seen >= 20 times: {len(common)}")
    print("sample new:", "".join(new[:80]))


if __name__ == "__main__":
    main()
