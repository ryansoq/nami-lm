#!/usr/bin/env python3
"""Turn fzmnm/TinyStoriesAdv-zh kid-level dialogues/encyclopedia into nami-lm rows.

The input is untrusted data: it is only parsed as JSON lines, never executed.
Run with python -I (isolated mode); the repo dir is added to sys.path for
privacy.py / exam.py.

    python -I tools_kidsqa.py --qa  RAW/*多轮对话.jsonl --out-qa  staging/kids_qa.jsonl \
                              --text RAW/*大百科.jsonl  --out-text staging/kids_text.jsonl

--qa files hold sessions of "问：… / 答：…" turns (幼儿园_多轮对话, 小学_多轮对话).
Each turn becomes {"q", "a", "src"}:
  * the addressee prefix of the question ("人工智能助手，", "小助手，") and a
    vocative at the start of the answer ("小朋友，") are dropped;
  * session closers (謝謝 / 再見 / 拜拜 in the question) are dropped, and the
    vocatives 小助手 / 小朋友 / 小同學 are cut out wherever they are a form of address;
  * a question that leans on the session topic through a pronoun (它/它們/
    這個/那個/他們…) and does not name the topic keyword is dropped, because
    out of context it is unanswerable;
  * the answer is cut at a sentence end to at most MAX_A characters (train.py
    truncates sequences at 64 tokens); q at most MAX_Q characters.
--text files (encyclopedia articles) become {"text"} sentences of at most
MAX_T characters, split at sentence ends, for a stage-1 / plain-text corpus.

Everything is converted with opencc s2twp (Taiwan phrasing), quotes become
「」『』, and a line with any character outside tools_tinystories_zh.ALLOWED
(so no Latin letters) is dropped. Then: privacy.is_private rows are dropped;
duplicate questions (normalised as exam._plain) keep their first answer;
duplicate sentences are dropped; and every q / sentence is checked against
exam v1 (all 122 items, held-out included) and exam v2 (420 items): exact
match after exam._plain or character-bigram Jaccard >= 0.7 drops the row.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import opencc  # noqa: E402  # pyright: ignore[reportMissingImports]  (optional dep)

import exam  # noqa: E402
import exam2_items  # noqa: E402
from privacy import is_private  # noqa: E402
from tools_tinystories_zh import ALLOWED, TW_QUOTES  # noqa: E402

MAX_Q, MAX_A, MAX_T = 30, 60, 60
TURN = re.compile(r"^(问|答)[:：]\s*(.*)$")
Q_ADDR = re.compile(r"^(人工智能助手|人工智慧助手|智慧助手|智能助手|小助手|助手|AI助手|機器人|老師)[，,、]\s*")
A_VOC = re.compile(r"^(親愛的)?(小朋友|小朋友們|同學們|小同學|孩子|小寶貝)[，,！!]\s*")
PRONOUN = re.compile(r"它|牠|他們|她們|這個|那個|這些|那些|這種|那種|這樣|那樣|這裡|那裡")
SENT_END = re.compile(r"(?<=[。！？!?])")
# Session closers ("謝謝你，小助手！") teach nothing and would make every chat end in
# "不客氣，小朋友"; vocatives (小助手 / 小朋友 used as a form of address) don't fit Nami.
CLOSER = re.compile(r"謝謝|再見|拜拜")
VOC = re.compile(r"[，,]?\s*(小助手|人工智慧助手|小朋友們?|小同學)(?=[，,！!。？?]|$)")


def cut(s: str, limit: int) -> str:
    """Longest prefix of whole sentences within limit ('' if the first is too long)."""
    out = ""
    for part in SENT_END.split(s):
        if not part:
            continue
        if len(out) + len(part) > limit:
            break
        out += part
    return out.strip()


def topic_of(text: str, cc) -> str:
    first = text.split("\n", 1)[0]
    return cc.convert(first.rsplit("/", 1)[-1].strip()) if first.startswith("meta_tag:") else ""


class ExamGuard:
    """exact (exam._plain) or bigram Jaccard >= 0.7 against exam v1 + v2."""

    def __init__(self):
        qs = [q for q, _, _ in exam.items()] + [it[0] for it in exam2_items.all_items()]
        self.plain = {exam._plain(q) for q in qs}
        self.grams = [exam._bigrams(exam._plain(q)) for q in qs]
        self.index = {}
        for i, g in enumerate(self.grams):
            for b in g:
                self.index.setdefault(b, []).append(i)

    def hits(self, text: str) -> bool:
        p = exam._plain(text)
        if p in self.plain:
            return True
        g = exam._bigrams(p)
        cand = {i for b in g for i in self.index.get(b, ())}
        return any(len(g & self.grams[i]) / len(g | self.grams[i]) >= 0.7 for i in cand)


def read(paths):
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                try:
                    yield Path(path).stem, json.loads(raw)["text"]
                except (ValueError, KeyError, TypeError):
                    continue


def tw(cc, s: str) -> str:
    return cc.convert(s).translate(TW_QUOTES).strip()


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", nargs="*", default=[])
    ap.add_argument("--out-qa")
    ap.add_argument("--text", nargs="*", default=[])
    ap.add_argument("--out-text")
    a = ap.parse_args()
    cc = opencc.OpenCC("s2twp")
    guard = ExamGuard()
    stats = Counter()

    if a.qa:
        seen, rows = set(), []
        for src, text in read(a.qa):
            stats["sessions"] += 1
            topic = topic_of(text, cc)
            q = None
            for line in text.split("\n"):
                m = TURN.match(line.strip())
                if not m:
                    continue
                if m.group(1) == "问":
                    q = m.group(2)
                    continue
                if q is None:
                    continue
                stats["turns"] += 1
                qq = Q_ADDR.sub("", tw(cc, q))
                aa = A_VOC.sub("", tw(cc, m.group(2)))
                q = None
                if CLOSER.search(qq):
                    stats["drop_closer"] += 1
                    continue
                qq = VOC.sub("", qq).lstrip("，,！! ")
                aa = VOC.sub("", aa).lstrip("，,！! ")
                if not (ALLOWED.match(qq) and ALLOWED.match(aa)):
                    stats["drop_chars"] += 1
                    continue
                if PRONOUN.search(qq) and not (topic and topic in qq):
                    stats["drop_context"] += 1
                    continue
                aa = cut(aa, MAX_A)
                if len(qq) > MAX_Q or len(qq) < 3 or len(aa) < 4:
                    stats["drop_length"] += 1
                    continue
                if is_private(qq, aa):
                    stats["drop_private"] += 1
                    continue
                key = exam._plain(qq)
                if key in seen:
                    stats["drop_dup"] += 1
                    continue
                if guard.hits(qq):
                    stats["drop_exam"] += 1
                    continue
                seen.add(key)
                rows.append({"q": qq, "a": aa, "src": f"fzmnm/{src}"})
        with open(a.out_qa, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats["qa_rows"] = len(rows)
        stats["qa_chars"] = sum(len(r["q"]) + len(r["a"]) for r in rows)

    if a.text:
        seen, n, chars = set(), 0, 0
        with open(a.out_text, "w", encoding="utf-8") as f:
            for src, text in read(a.text):
                stats["articles"] += 1
                for line in text.split("\n")[1:]:
                    line = tw(cc, line.replace("**", "").lstrip("#").strip())
                    if not line or not ALLOWED.match(line):
                        continue
                    for part in SENT_END.split(line):
                        s = part.strip()
                        if not (8 <= len(s) <= MAX_T) or is_private(s):
                            continue
                        k = exam._plain(s)
                        if k in seen:
                            continue
                        if guard.hits(s):
                            stats["text_drop_exam"] += 1
                            continue
                        seen.add(k)
                        f.write(json.dumps({"text": s, "src": f"fzmnm/{src}"},
                                           ensure_ascii=False) + "\n")
                        n += 1
                        chars += len(s)
        stats["text_rows"], stats["text_chars"] = n, chars

    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
