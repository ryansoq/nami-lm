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
    python exam.py --v2 [dir]       # exam v2 (exam2_items.py, 400+ items)
    python exam.py --v2 --check     # v2 items vs training data (exact + near-dup)
    python exam.py --choice [--full] [dir]   # option log-likelihood exam (50 v2 items)
    python exam.py --assistant [--no-gen] [dir]  # assistant v0: type/urgency + ack format

--choice (2026-12-18): does the model *know* an answer it fails to *say*? For
each item in exam_choice_items.py it scores the gold answer and 2 distractors
(other items' gold answers that miss this item's keywords) by
log P(answer + ∎ | chat prompt) and checks that gold ranks first. Distractors
come from all items ("any") or the same kind only ("same", harder). Scores:
norm = mean log-prob per token, sum = total, pmi = sum - log P(answer | a
content-free prompt "請回答？"), which removes the model's prior for its own
persona-style answers. Generated answers (web_chat.chat, the exam v2 hit) are
scored too, for the know/say 2x2. Chance is 1/3.

Prints one line per item and `exam_summary={...}` at the end.
"""
import json
import os
import re
import sys
from typing import Any, cast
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


def holdout_collides(q: str) -> bool:
    """True if a training question is a held-out exam v1 question: same _norm key,
    or the same text after _plain (lowercase, 妳→你, no punctuation/spaces)."""
    return _norm(q) in holdout() or _plain(q) in {_plain(h) for h in HOLDOUT}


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


# --- Exam v2 (2026-12-16): exam2_items.py, 400+ items, run with --v2 ------

def _plain(s: str) -> str:
    """Normalisation for overlap checks: lowercase, 妳→你, no punctuation/space."""
    s = s.lower().replace("妳", "你")
    return "".join(c for c in s if c.isalnum())


def _bigrams(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}


def training_texts(root: Path | None = None) -> list[str]:
    """Every question / sentence nami-lm can be trained on: the corpus file,
    the stage-1 and generated sentences, and the teacher memory folder."""
    out = []
    files = [HERE / "data" / "phase0_qa.jsonl", HERE / "data" / "stage1.jsonl",
             HERE / "data" / "gen_sentences.txt"]
    root = root or clawd_root()
    if root:
        files += sorted((root / "memory" / "nami-lm-corpus").glob("*"))
    for f in files:
        if not f.is_file():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if f.suffix == ".jsonl":
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                out += [d[k] for k in ("q", "text", "a") if isinstance(d.get(k), str)]
            elif line.strip():
                out.append(line)
    return out


_V2_INDEX = None


def v2_collides(text: str, threshold: float = 0.7) -> bool:
    """True if text equals or nearly equals an exam v2 question (same test as
    overlap_v2). synthesize_qa.py drops such rows so v2 stays held out."""
    global _V2_INDEX
    if _V2_INDEX is None:
        import exam2_items
        plains = [_plain(q) for q, _, _ in exam2_items.all_items()]
        idx: dict[str, list[set]] = {}
        for p in plains:
            b = _bigrams(p)
            for g in b:
                idx.setdefault(g, []).append(b)
        _V2_INDEX = (set(plains), idx)
    exact, idx = _V2_INDEX
    p = _plain(text)
    if not p or len(p) > 60:
        return False
    if p in exact:
        return True
    bt = _bigrams(p)
    for g in bt:
        for bq in idx.get(g, ()):
            if len(bq & bt) / len(bq | bt) >= threshold:
                return True
    return False


def overlap_v2(threshold: float = 0.7) -> list[tuple[str, str, float]]:
    """Exam v2 questions that equal (score 1.0) or nearly equal a training
    text: character-bigram Jaccard >= threshold on _plain() forms."""
    import exam2_items
    texts = {_plain(t) for t in training_texts()}
    texts.discard("")
    index: dict[str, list[str]] = {}
    for t in texts:
        if len(t) <= 60:  # long story lines cannot be near-duplicates of a question
            for g in _bigrams(t):
                index.setdefault(g, []).append(t)
    hits = []
    for q, _, _ in exam2_items.all_items():
        p = _plain(q)
        if p in texts:
            hits.append((q, p, 1.0))
            continue
        bq = _bigrams(p)
        best, best_t = 0.0, ""
        for t in {t for g in bq for t in index.get(g, ())}:
            bt = _bigrams(t)
            j = len(bq & bt) / len(bq | bt)
            if j > best:
                best, best_t = j, t
        if best >= threshold:
            hits.append((q, best_t, round(best, 2)))
    return hits


def hit_v2(answer: str, keywords) -> bool:
    """hit(), but an all-digit keyword must be a whole number in the answer."""
    low = answer.lower()
    for k in keywords:
        if k.isdigit() and k.isascii():
            if re.search(rf"(?<!\d){k}(?!\d)", low):
                return True
        elif k.lower() in low:
            return True
    return False


def score_v2(model_dir: Path, quiet: bool = False) -> dict:
    import numpy as np
    import web_chat
    import exam2_items
    web_chat.MODEL_DIR = Path(model_dir)
    web_chat._MODEL = web_chat._TOK = None
    res = {"exam2_total": 0, "exam2_all": 0, "by_kind": {}, "answers": {}}
    for q, kws, kind in exam2_items.all_items():
        np.random.seed(0)
        ans = web_chat.chat(q)
        ok = hit_v2(ans, kws)
        res["exam2_total"] += ok
        res["exam2_all"] += 1
        k = res["by_kind"].setdefault(kind.split("-")[0], [0, 0])
        k[0] += ok
        k[1] += 1
        res["answers"][q] = ans
        if not quiet:
            print(f"  {'✅' if ok else '❌'} [{kind}] {q!r} → {ans!r}  (any of {kws})")
    return res


CHOICE_NEUTRAL = "請回答？"  # PMI baseline: the answer after a content-free question
CHOICE_KINDS = ("para", "everyday", "reason", "ocean", "unknown")


def choice_items(full: bool = False) -> list[tuple[str, str, list, str]]:
    """(question, gold answer, v2 keywords, kind) for each --choice item."""
    import exam2_items
    import exam_choice_items as ci
    gold = dict(ci.GOLD, **(ci.FULL if full else {}))
    v2 = {q: (kws, kind.split("-")[0]) for q, kws, kind in exam2_items.all_items()}
    missing = [q for q in gold if q not in v2]
    if missing:
        raise ValueError(f"choice items not in exam v2: {missing}")
    return [(q, a, v2[q][0], v2[q][1]) for q, a in gold.items()]


def choice_distractors(q: str, gold: dict, kws: dict, pool, rng, k: int = 2,
                       fallback=None) -> list[str]:
    """k answers of other items in `pool` that differ from q's gold and miss
    q's keywords. Falls back to `fallback` (all items) when the pool is too
    small, e.g. "unknown" items all share one correct answer."""
    cands = sorted({gold[o] for o in pool if o != q and gold[o] != gold[q]
                    and not hit_v2(gold[o], kws[q])})
    if len(cands) < k:
        if fallback is None:
            raise ValueError(f"not enough distractors for {q!r}")
        return choice_distractors(q, gold, kws, fallback, rng, k)
    return rng.sample(cands, k)


def option_logp(model, prompt_ids: list, answer_ids: list) -> tuple[float, float, int]:
    """(mean, sum, n) of log P(answer_ids | prompt_ids), teacher-forced.
    The prompt is cut from the left so prompt + answer fit max_seq_len."""
    import numpy as np
    room = model.max_seq_len - len(answer_ids)
    pid = list(prompt_ids)[-max(room, 1):]
    ids = pid + list(answer_ids)
    logits = np.asarray(model.forward(ids[:-1]).data, dtype=np.float64)
    logits = logits.reshape(-1, logits.shape[-1])
    lp = logits - logits.max(-1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    s = float(sum(lp[len(pid) - 1 + i, t] for i, t in enumerate(answer_ids)))
    return s / len(answer_ids), s, len(answer_ids)


def _argmax0(xs) -> int:
    """1 if the first option (gold) strictly beats every distractor."""
    return int(all(xs[0] > x for x in xs[1:]))


def score_choice(model_dir: Path, full: bool = False, quiet: bool = False,
                 seed: int = 0, gen: bool = True) -> dict:
    import random
    import numpy as np
    import web_chat
    web_chat.MODEL_DIR = Path(model_dir)
    web_chat._MODEL = web_chat._TOK = None
    web_chat._load_model()
    model, tok = web_chat._MODEL, cast(Any, web_chat._TOK)  # set by _load_model()
    eos = tok.token2id["∎"]
    items = choice_items(full)
    gold = {q: a for q, a, _, _ in items}
    kws = {q: k for q, _, k, _ in items}
    kind_of = {q: kd for q, _, _, kd in items}
    qs = list(gold)
    rng = random.Random(seed)
    neutral = tok.encode(CHOICE_NEUTRAL)
    cache = {}

    def lp(prompt, a):
        key = (tuple(prompt), a)
        if key not in cache:
            cache[key] = option_logp(model, prompt, tok.encode(a) + [eos])
        return cache[key]

    rows = []
    for q in qs:
        prompt = tok.encode(web_chat._pick_prompt(
            web_chat._normalize(q).rstrip("?？") + "？"))
        row = {"q": q, "kind": kind_of[q], "gold": gold[q],
               "oov": [t for t in tok._tokenize(gold[q]) if t not in tok.token2id]}
        if gen:
            np.random.seed(0)
            row["gen"] = web_chat.chat(q)
            row["gen_hit"] = int(hit_v2(row["gen"], kws[q]))
        for mode, pool in (("any", qs), ("same", [o for o in qs if kind_of[o] == kind_of[q]])):
            opts = [gold[q]] + choice_distractors(q, gold, kws, pool, rng, fallback=qs)
            sc = [lp(prompt, o) for o in opts]
            pmi = [s[1] - lp(neutral, o)[1] for s, o in zip(sc, opts)]
            row[mode] = {"opts": opts,
                         "norm": [round(s[0], 3) for s in sc],
                         "sum": [round(s[1], 2) for s in sc],
                         "pmi": [round(x, 2) for x in pmi],
                         "ok_norm": _argmax0([s[0] for s in sc]),
                         "ok_sum": _argmax0([s[1] for s in sc]),
                         "ok_pmi": _argmax0(pmi)}
        rows.append(row)
        if not quiet:
            g = "" if not gen else f" gen{'✅' if row['gen_hit'] else '❌'} → {row['gen']!r}"
            print(f"  {'✅' if row['any']['ok_norm'] else '❌'}any "
                  f"{'✅' if row['any']['ok_pmi'] else '❌'}pmi "
                  f"{'✅' if row['same']['ok_norm'] else '❌'}same [{row['kind']}] {q}{g}",
                  flush=True)

    def agg(rs):
        out = {"n": len(rs)}
        for mode in ("any", "same"):
            for sc in ("norm", "sum", "pmi"):
                out[f"{mode}_{sc}"] = sum(r[mode][f"ok_{sc}"] for r in rs)
        if gen:
            out["gen_hit"] = sum(r["gen_hit"] for r in rs)
        return out

    res = {"choice_total": sum(r["any"]["ok_norm"] for r in rows),
           "choice_pmi_total": sum(r["any"]["ok_pmi"] for r in rows),
           "choice_all": len(rows), "variant": "full" if full else "short",
           "all": agg(rows),
           "by_kind": {k: agg([r for r in rows if r["kind"] == k]) for k in CHOICE_KINDS},
           "oov_items": [r["q"] for r in rows if r["oov"]], "rows": rows}
    if gen:  # know = gold ranks first (any/norm); say = generated answer hits
        know = [r["any"]["ok_norm"] for r in rows]
        say = [r["gen_hit"] for r in rows]
        res["know_say"] = {
            "know_and_say": sum(k and s for k, s in zip(know, say)),
            "know_not_say": sum(k and not s for k, s in zip(know, say)),
            "say_not_know": sum(s and not k for k, s in zip(know, say)),
            "neither": sum(not k and not s for k, s in zip(know, say))}
    return res


def classify_item(lp, frame: str, msg: str, options: dict, gold: str) -> dict:
    """One assistant classification item. `options` maps label -> option text;
    `lp(prompt_text, option_text)` returns option_logp's (mean, sum, n).
    norm = mean log-prob per token; pmi = sum - sum under the empty-message
    frame (removes the model's prior for each label). The prediction is the
    argmax; ok means the gold label strictly beats every other label."""
    labels = list(options)
    sc = {l: lp(frame.format(msg), options[l]) for l in labels}
    pmi = {l: sc[l][1] - lp(frame.format(""), options[l])[1] for l in labels}
    out = {}
    for name, val in (("norm", {l: sc[l][0] for l in labels}), ("pmi", pmi)):
        pred = max(labels, key=lambda l: val[l])
        out[f"pred_{name}"] = pred
        out[f"ok_{name}"] = _argmax0([val[gold]] + [val[l] for l in labels if l != gold])
    return out


def score_assistant(model_dir: Path, quiet: bool = False, gen: bool = True) -> dict:
    """Assistant v0 bank (assistant_choice_items.py): message type and urgency
    by option likelihood (word and sentence options, norm and PMI), plus the
    acknowledge-format rate on the held-out task messages when gen=True."""
    from collections import Counter
    import numpy as np
    import assistant_choice_items as ac
    import web_chat
    web_chat.MODEL_DIR = Path(model_dir)
    web_chat._MODEL = web_chat._TOK = None
    web_chat._load_model()
    model, tok = web_chat._MODEL, cast(Any, web_chat._TOK)  # set by _load_model()
    eos = tok.token2id["∎"]
    cache = {}

    def lp(prompt, a):
        key = (prompt, a)
        if key not in cache:
            cache[key] = option_logp(model, tok.encode(prompt), tok.encode(a) + [eos])
        return cache[key]

    tasks = (("type", ac.TYPE_FRAME, ac.TYPE_OPTIONS, 1),
             ("urgency", ac.URGENCY_FRAME, ac.URGENCY_OPTIONS, 2))
    res = {"n": len(ac.ITEMS), "tasks": {}, "rows": []}
    for task, frame, styles, col in tasks:
        golds = [it[col] for it in ac.ITEMS]
        t = res["tasks"][task] = {"majority": max(Counter(golds).values()),
                                  "chance": round(len(ac.ITEMS) / len(styles["word"]), 1)}
        for style, opts in styles.items():
            rs = [classify_item(lp, frame, it[0], opts, it[col]) for it in ac.ITEMS]
            for sc in ("norm", "pmi"):
                t[f"{style}_{sc}"] = sum(r[f"ok_{sc}"] for r in rs)
                t[f"{style}_{sc}_preds"] = dict(Counter(r[f"pred_{sc}"] for r in rs))
            for it, r in zip(ac.ITEMS, rs):
                res["rows"].append({"msg": it[0], "task": task, "style": style,
                                    "gold": it[col], **r})
    if gen:
        acks = []
        for task in ac.ACK_HELDOUT:
            np.random.seed(0)
            reply = web_chat.chat(ac.ACK_PREFIX + task)
            acks.append({"task": task, "reply": reply, **ac.ack_ok(reply, task)})
            if not quiet:
                print(f"  {'✅' if acks[-1]['fmt'] else '❌'} {ac.ACK_PREFIX}{task} → {reply!r}",
                      flush=True)
        res["ack"] = {"n": len(acks), "fmt": sum(a["fmt"] for a in acks),
                      "copy": sum(a["copy"] for a in acks), "rows": acks}
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    d = Path(args[0]) if args else (
        HERE / "runs" / "best" if (HERE / "runs" / "best" / "model_weights.json").exists() else HERE)
    if "--check" in sys.argv:  # exam v2 must never overlap the training data
        hits = overlap_v2()
        for q, t, j in hits:
            print(f"  OVERLAP {j:.2f} {q!r} ~ {t!r}")
        print(f"exam2 overlap: {len(hits)} item(s)")
        return 1 if hits else 0
    if "--assistant" in sys.argv:
        print(f"📝 assistant v0 exam on {d}")
        r = score_assistant(d, quiet="--quiet" in sys.argv, gen="--no-gen" not in sys.argv)
        for task, t in r["tasks"].items():
            print(f"📊 {task}: word norm {t['word_norm']}/{r['n']}, word pmi {t['word_pmi']}/{r['n']}, "
                  f"sentence norm {t['sentence_norm']}/{r['n']}, sentence pmi "
                  f"{t['sentence_pmi']}/{r['n']} (chance {t['chance']}, majority {t['majority']})")
        if "ack" in r:
            print(f"📊 acknowledge: format {r['ack']['fmt']}/{r['ack']['n']}, "
                  f"copied task {r['ack']['copy']}/{r['ack']['n']}")
        summary = {k: v for k, v in r.items() if k != "rows"}
        if "ack" in summary:
            summary["ack"] = {k: v for k, v in r["ack"].items() if k != "rows"}
        print(f"assistant_summary={json.dumps(summary, ensure_ascii=False)}")
        return 0
    if "--choice" in sys.argv:
        print(f"📝 choice exam on {d}")
        r = score_choice(d, full="--full" in sys.argv, quiet="--quiet" in sys.argv)
        kinds = ", ".join(f"{k} {v['any_norm']}/{v['any_pmi']}/{v['n']}"
                          for k, v in r["by_kind"].items())
        print(f"📊 Choice exam ({r['variant']}): any/norm {r['choice_total']}/{r['choice_all']}, "
              f"any/pmi {r['choice_pmi_total']}/{r['choice_all']}, "
              f"same/norm {r['all']['same_norm']}/{r['choice_all']} "
              f"[norm/pmi/n: {kinds}] chance {r['choice_all'] / 3:.1f}")
        if "know_say" in r:
            print(f"   know&say {r['know_say']['know_and_say']}, know-not-say "
                  f"{r['know_say']['know_not_say']}, say-not-know "
                  f"{r['know_say']['say_not_know']}, neither {r['know_say']['neither']}")
        summary = {k: v for k, v in r.items() if k != "rows"}
        print(f"choice_summary={json.dumps(summary, ensure_ascii=False)}")
        return 0
    if "--v2" in sys.argv:
        print(f"📝 exam v2 on {d}")
        r = score_v2(d, quiet="--quiet" in sys.argv)
        kinds = ", ".join(f"{k} {a}/{b}" for k, (a, b) in r["by_kind"].items())
        print(f"📊 Exam v2: {r['exam2_total']}/{r['exam2_all']} ({kinds})")
        print(f"exam2_summary={json.dumps(r, ensure_ascii=False)}")
        return 0
    print(f"📝 exam on {d}")
    r = score(d, quiet="--quiet" in sys.argv)
    print(f"📊 Exam: {r['exam_total']}/{r['exam_all']} "
          f"(fixed {r['exam_fixed']}/{r['exam_fixed_all']}, "
          f"held-out {r['exam_holdout']}/{r['exam_holdout_all']})")
    print(f"exam_summary={json.dumps(r, ensure_ascii=False)}")


if __name__ == "__main__":
    sys.exit(main())
