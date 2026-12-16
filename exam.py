#!/usr/bin/env python3
"""Exam axis: does nami-lm answer the questions people actually ask, in any
phrasing? eval.py measures recall of the exact training questions; this
measures answers.

An exam item is (question, accepted keywords). A hit = the answer the
OpenAI server would give (web_chat.chat on that checkpoint) contains any
accepted keyword (ASCII case-insensitive). Items:

  * FIXED: ten everyday prompts, keywords chosen by hand.
  * every q in <clawd>/memory/nami-lm-corpus/teacher-qa-*.jsonl, keywords
    from its answer (ANSWER_KEYWORDS, else ASCII words of the answer).
  * HOLDOUT: one paraphrase per teacher topic (rows sharing an answer) is
    removed from the training corpus by synthesize_qa.py and appears only
    here, so part of the exam measures generalisation, not memorisation.

    python exam.py                  # score runs/best (else the repo root)
    python exam.py <model_dir>      # dir with model_weights.json + tokenizer_vocab.json

Prints one line per item and `exam_summary={...}` at the end.
"""
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent

FIXED = [
    ("妳是誰？", ["nami-lm"]),  # 2026-12-15: Ryan named her nami-lm; "Nami" is her teacher
    ("你叫什麼名字？", ["nami-lm"]),
    ("Nami是誰？", ["技術長", "老師", "AI"]),
    ("Ryan是誰？", ["工程師", "人類夥伴"]),
    ("妳喜歡什麼？", ["學", "海洋", "TCR"]),
    ("Kaspa是什麼？", ["BlockDAG", "GHOSTDAG", "GhostDag"]),
    ("今天天氣好嗎？", ["看不到", "不知道"]),
    ("現在幾點？", ["看不到", "不知道"]),
    ("什麼是蒸餾？", ["小模型", "老師", "學生"]),
    ("妳好", ["你好", "哈囉"]),
]

# Distinctive words of each teacher answer (2-3 each).
ANSWER_KEYWORDS = {
    "我是 nami-lm，是 Nami 訓練的小模型": ["nami-lm", "小模型"],
    "Nami 是 Ryan 的 AI 技術長，也是我的老師": ["技術長", "老師", "AI"],
    "Ryan 是 Nami 的人類夥伴，是工程師": ["人類夥伴", "工程師"],
    "我喜歡學新東西，也喜歡海洋和水": ["學新東西", "海洋"],
    "Kaspa 是用 BlockDAG 的區塊鏈，共識叫 GHOSTDAG": ["BlockDAG", "GHOSTDAG"],
    "我看不到天氣喔，可以看看窗外或查氣象": ["看不到", "窗外", "氣象"],
    "我看不到時鐘，請看一下手機的時間": ["看不到", "時鐘", "手機"],
    "蒸餾是小模型學大模型的回答": ["小模型", "大模型"],
    "MoE 是很多專家的模型，每次只叫幾個專家做事": ["專家"],
    "我是用 numpy-grad 訓練的小型 Transformer": ["numpy-grad", "Transformer"],
    "Transformer 是用注意力機制的神經網路": ["注意力", "神經網路"],
    "你好！我是 nami-lm": ["你好", "nami-lm"],
    "不客氣！": ["不客氣"],
    "我會回答簡單的問題，還在學習": ["回答", "簡單", "學習"],
    "不知道就說不知道，這是誠實": ["不知道", "誠實"],
}


def clawd_root() -> Path | None:
    for c in (os.environ.get("NAMI_CLAWD"), str(Path.home() / "clawd"), "D:/Nami"):
        if c and Path(c).is_dir():
            return Path(c)
    return None


def _norm(q: str) -> str:
    """Question key as train.py sees it (trailing ?／？ dropped)."""
    return q.strip().rstrip("?？")


def teacher_rows(root: Path | None = None) -> list[tuple[str, str]]:
    root = root or clawd_root()
    rows = []
    if root is None:
        return rows
    # Opt-in teacher files (corpus_files.OPT_IN) are never exam items, even
    # when switched on for training: the v1 item set stays pinned.
    from corpus_files import curated_files
    for path in curated_files(root / "memory" / "nami-lm-corpus", "teacher-qa-*.jsonl",
                              opt_in=False):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
                q, a = d["q"].strip(), d["a"].strip()
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            if q and a:
                rows.append((q, a))
    return rows


# One paraphrase per teacher topic, never trained on (synthesize_qa.py drops
# any corpus row with one of these questions, from any source). Pinned: the
# set was picked from teacher-qa-2026-12-15.jsonl (last non-FIXED row of each
# topic with 2+ rows) and must not move when more teacher files arrive, or
# held-out scores stop being comparable across runs.
HOLDOUT = [
    "妳是哪位？", "Nami 是做什麼的？", "Ryan 是做什麼的？", "妳最喜歡做什麼？",
    "介紹一下 Kaspa", "現在幾度？", "今天是幾號？", "模型蒸餾是什麼？",
    "MoE 模型是什麼？", "妳用什麼訓練？", "嗨", "謝謝妳", "妳能做什麼？",
]


def holdout(rows=None) -> set[str]:
    """The held-out questions as _norm keys (rows is ignored; kept for callers)."""
    return {_norm(q) for q in HOLDOUT}


def _keywords(answer: str) -> list[str]:
    if answer in ANSWER_KEYWORDS:
        return ANSWER_KEYWORDS[answer]
    words = sorted(set(re.findall(r"[A-Za-z][\w-]+", answer)), key=len, reverse=True)
    return words[:3] or [answer[:4]]


def items(rows=None) -> list[tuple[str, list[str], str]]:
    """(question, keywords, kind) with kind fixed / teacher / holdout."""
    rows = teacher_rows() if rows is None else rows
    held = holdout(rows)
    out, seen = [], set()
    for q, kws in FIXED:
        out.append((q, kws, "fixed"))
        seen.add(_norm(q))
    for q, a in rows:
        if _norm(q) in seen:
            continue
        seen.add(_norm(q))
        out.append((q, _keywords(a), "holdout" if _norm(q) in held else "teacher"))
    return out


def hit(answer: str, keywords) -> bool:
    low = answer.lower()
    return any(k.lower() in low for k in keywords)


def score(model_dir: Path, quiet: bool = False) -> dict:
    import numpy as np
    import web_chat
    web_chat.MODEL_DIR = Path(model_dir)
    web_chat._MODEL = web_chat._TOK = None
    res = {"exam_total": 0, "exam_all": 0, "exam_fixed": 0, "exam_fixed_all": 0,
           "exam_holdout": 0, "exam_holdout_all": 0, "answers": {}}
    for q, kws, kind in items():
        np.random.seed(0)  # generate() samples at temperature 0.05
        ans = web_chat.chat(q)
        ok = hit(ans, kws)
        res["exam_total"] += ok
        res["exam_all"] += 1
        if kind in ("fixed", "holdout"):
            res[f"exam_{kind}"] += ok
            res[f"exam_{kind}_all"] += 1
        res["answers"][q] = ans
        if not quiet:
            print(f"  {'✅' if ok else '❌'} [{kind}] {q!r} → {ans!r}  (any of {kws})")
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    d = Path(args[0]) if args else (
        HERE / "runs" / "best" if (HERE / "runs" / "best" / "model_weights.json").exists() else HERE)
    print(f"📝 exam on {d}")
    r = score(d, quiet="--quiet" in sys.argv)
    print(f"📊 Exam: {r['exam_total']}/{r['exam_all']} "
          f"(fixed {r['exam_fixed']}/{r['exam_fixed_all']}, "
          f"held-out {r['exam_holdout']}/{r['exam_holdout_all']})")
    print(f"exam_summary={json.dumps(r, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
