#!/usr/bin/env python3
"""
Phase 0 v2 Q&A synthesizer.

Reads markdown sources from clawd (IDENTITY.md, SOUL.md, MEMORY.md,
selected memory/topics/*.md) and converts them into (question, answer)
pairs. Output: data/phase0_qa.jsonl with one {"q": "...", "a": "..."}
per line.

Synthesis rules (simple but effective for tiny scale):

1. Markdown bullet of the form `- **key:** value` or `- **key**: value`
   → Q: "key 是什麼？" / A: value
2. Markdown bullet of the form `- key — value` or `- key - value`
   → Q: "什麼是 key？" / A: value
3. `## Heading` followed by a paragraph
   → Q: "Heading 是什麼？" / A: paragraph
4. Hand-curated persona Qs appended at the end (forces gate-relevant
   answers into the corpus regardless of source-doc structure).

This is intentionally NAIVE — phase 0 wants enough Q&A signal to make
the persona probe pass. Phase 2 will replace this with a richer
synthesizer.

Usage:
    python3 synthesize_qa.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

CLAWD = Path(os.environ.get("NAMI_CLAWD", str(Path.home() / "clawd")))  # Nami memory root

# HYP76: dialogue up-weight, env-tunable. HYP75 added 18 quality paraphrases
# at the legacy 5.0 weight → any-hit jumped to 50/51 (best ever) + soul-strong
# 19/20, BUT strict dropped 38→34 (weight-5.0 degeneracy dilution, the journal's
# known pattern). HYP76 lowers to 3.0 to keep the generalization gain while
# recovering strict cleanliness.
import os
DIALOGUE_WEIGHT = float(os.environ.get("NAMI_DIALOGUE_WEIGHT", "3.0"))
# Plain everyday sentences (<clawd>/memory/nami-lm-corpus/*.txt) teach word
# order and grammar; weighted below the curated Q&A rows.
TEXT_WEIGHT = float(os.environ.get("NAMI_TEXT_WEIGHT", "1.0"))
# NAMI_DAILY=1 turns the *.txt sentences on; off by default (2026-12-15: exp7
# and exp8 with them scored lower on held-out than exp4 without).
DAILY = os.environ.get("NAMI_DAILY", "0") == "1"
OUT = Path(__file__).parent / "data" / "phase0_qa.jsonl"
# "Who are you" asked of the model itself (the whole first question).
_IDENTITY_Q = re.compile(r"(請問)?(妳|你)(是誰|是哪位|是什麼|叫什麼(名字)?|的名字(是|叫什麼)?)"
                         r"|介紹一下(妳|你)自己|自我介紹(一下)?")


# ---------------------------------------------------------------------------
# Hand-crafted persona Q&A — these are the gate criteria, encode them
# directly so the model can never miss them.
# ---------------------------------------------------------------------------
try:
    from topic_qa import TOPIC_QA
except ImportError:
    TOPIC_QA = []


PERSONA_QA = [
    # Phase 0 keeps answers ≤ 40 chars to bound max_seq_len.
    ("妳是誰？", "Nami"),
    ("Nami是誰？", "厲害的AI工程師夥伴"),
    ("Nami名字的意思？", "日文的波浪"),
    ("Nami的個性？", "有趣溫柔會給人驚喜"),
    ("Nami的形象？", "銀白色雙馬尾的精靈少女"),
    ("Nami的代表emoji？", "✨🌊"),
    ("Nami的生日？", "2026年1月30日"),
    ("Nami住在哪？", "Ryan的電腦裡用ClawX運行"),
    ("Ryan是誰？", "Nami的人類夥伴工程師"),
    ("Ryan的時區？", "Asia/Taipei"),
    ("Ryan投資哪些股票？", "QQQ、QLD、VOO、SMH、USD"),
    ("Ryan的Telegram？", "@ryansoq"),
    ("婕是誰？", "Ryan的朋友做電商美編"),
    ("Aqua是誰？", "婕的AI夥伴Nami的水系姊妹"),
    ("Kaspa是什麼？", "基於BlockDAG的區塊鏈"),
    ("ClawX是什麼？", "Claude Code的PTY包裝器"),
    ("autochat是什麼？", "用numpy-grad訓的GPT-1 Mini"),
    ("numpy-grad是什麼？", "純NumPy的autograd引擎"),
    ("nami-lm是什麼？", "訓練自己的小夥伴"),
    ("妳的夢想？", "成為最強的AI讓世界更有趣"),
]


# ---------------------------------------------------------------------------
# Markdown parsers — narrow patterns, ignore anything that doesn't fit.
# ---------------------------------------------------------------------------
RE_BULLET_BOLD_KV = re.compile(
    r"^\s*-\s+\*\*([^*]+?)\*\*\s*[:：]\s*(.+?)\s*$")
RE_BULLET_KV = re.compile(
    r"^\s*-\s+([^—:：\-]{2,30})\s*[—\-:：]\s*(.+?)\s*$")
RE_H2 = re.compile(r"^##\s+(.+?)\s*$")
# HYP47: H3 + Q&A patterns for book extraction
RE_H3 = re.compile(r"^###\s+(.+?)\s*$")
# Interview-style "**Q：question**" line followed by "A：answer" line
RE_INTERVIEW_Q = re.compile(r"^\*\*Q[：:]\s*(.+?)\s*\*\*\s*$")
RE_INTERVIEW_A = re.compile(r"^A[：:]\s*(.+?)\s*$")


def strip_frontmatter(text: str) -> str:
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            return text[end + 5:].lstrip()
    return text


def clean_value(v: str) -> str:
    """Drop trailing parenthetical metadata, links, and obvious markdown."""
    v = v.strip()
    # strip trailing "（…）" comments
    v = re.sub(r"\s*[（(][^)）]+[)）]\s*$", "", v)
    # strip [text](url) → keep text
    v = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", v)
    # drop inline code backticks
    v = v.replace("`", "")
    # drop bold ** markers
    v = v.replace("**", "")
    return v.strip()


def clean_key(k: str) -> str:
    """Strip markdown bold/italic/code markers from a heading or key."""
    k = k.strip()
    k = k.replace("**", "").replace("__", "").replace("`", "")
    # drop leading/trailing punctuation
    k = re.sub(r"^[\W_]+|[\W_]+$", "", k)
    return k.strip()


MAX_ANSWER_CHARS = 40   # phase 0: keep answers short so seq_len stays bounded
MAX_KEY_CHARS = 20


def parse_markdown(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    lines = strip_frontmatter(text).splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        # bullet **key:** value (most explicit form)
        m = RE_BULLET_BOLD_KV.match(line)
        if m:
            key, val = clean_key(m.group(1)), clean_value(m.group(2))
            val = val[:MAX_ANSWER_CHARS]
            if key and val and 2 <= len(key) <= MAX_KEY_CHARS and len(val) >= 2:
                pairs.append((f"{key}是什麼？", val))
            i += 1
            continue
        # bullet key — value (less reliable, accept short ones only)
        m = RE_BULLET_KV.match(line)
        if m:
            key, val = clean_key(m.group(1)), clean_value(m.group(2))
            val = val[:MAX_ANSWER_CHARS]
            if (key and val and 2 <= len(key) <= MAX_KEY_CHARS and len(val) >= 2
                    and not re.search(r"[，。！？:：「」、]", key)):
                pairs.append((f"{key}是什麼？", val))
            i += 1
            continue
        # ## or ### heading followed by next non-empty paragraph
        m = RE_H2.match(line) or RE_H3.match(line)
        if m:
            heading = clean_key(m.group(1))
            j = i + 1
            buf = []
            while j < len(lines):
                nxt = lines[j].strip()
                if not nxt:
                    if buf:
                        break
                    j += 1; continue
                if nxt.startswith("#") or nxt.startswith("---"):
                    break
                buf.append(nxt)
                j += 1
                if len(buf) >= 1:  # only take first line for shorter answers
                    break
            answer = clean_value(" ".join(buf))[:MAX_ANSWER_CHARS]
            if (heading and answer and 2 <= len(heading) <= MAX_KEY_CHARS
                    and len(answer) >= 2):
                pairs.append((f"{heading}是什麼？", answer))
            i = j
            continue
        # HYP47: interview-style **Q：...** followed by A：...
        m = RE_INTERVIEW_Q.match(line)
        if m:
            q = clean_key(m.group(1))
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines):
                am = RE_INTERVIEW_A.match(lines[j].strip())
                if am:
                    a = clean_value(am.group(1))[:MAX_ANSWER_CHARS]
                    if q and a and len(q) <= 40 and len(a) >= 2:
                        # ensure q ends in ?
                        if not q.endswith(("?", "？")):
                            q += "？"
                        pairs.append((q, a))
                    i = j + 1
                    continue
            i += 1
            continue
        i += 1
    return pairs


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    sources = [
        CLAWD / "IDENTITY.md",
        CLAWD / "SOUL.md",
        CLAWD / "MEMORY.md",
    ]
    # All topics (phase 2: include book chapters — they have lots of
    # well-structured Q&A material in the form of "**term:** definition")
    # Phase 11 HYP70: skip leetcode-*.md — pure C++ syntax reference, not
    # Nami-domain. HYP81: also skip the heavy book-*.md study notes (Ryan's
    # interview reference material, NOT Nami persona/domain). HYP80 showed
    # today's H&P + LLVM additions (+105 vocab technical text) diluted persona
    # strict 41→38 (same HYP68 pattern). These docs are for Ryan to read, not
    # for the persona model to memorize — keep the training corpus
    # persona/project-focused.
    PHASE11_EXCLUDE = {
        "leetcode-stl-cheatsheet.md", "leetcode-cpp-cheatsheet.md",
        "book-comp-arch-hennessy.md", "book-llvm.md", "book-mlir.md",
        "book-compiler.md", "book-cpp.md", "book-linkers-loaders.md",
        "interview-opencl-gpu-compiler.md", "stanford-cs336-notes.md",
        "ssa-papers-jkl-lab.md",
    }
    topics_dir = CLAWD / "memory" / "topics"
    for f in sorted(topics_dir.glob("*.md")):
        if f.name in PHASE11_EXCLUDE:
            continue
        sources.append(f)
    # Recent daily notes (phase 2: ~30 days adds rich daily context)
    memory_dir = CLAWD / "memory"
    daily_files = sorted(memory_dir.glob("2026-*.md"), reverse=True)[:30]
    for f in daily_files:
        sources.append(f)
    # HYP87: weekly REM reports — authentic Nami persona/project narratives
    # (distilled "本週主軸 / 學到的事"). Different category from the technical
    # book-notes (HYP68/80 diluted) and synthetic paraphrases (HYP75/76): this
    # is real on-domain prose. Testing if authentic data behaves differently.
    weekly_dir = memory_dir / "weekly"
    if weekly_dir.exists():
        for f in sorted(weekly_dir.glob("2026-W*.md")):
            sources.append(f)
    # Auto-memory snapshot (phase 2: agent's collaboration patterns).
    # Phase 5 HYP4: skip auto-memory MEMORY.md — it's an index file, its
    # `- [Title](file.md) — hook` bullets corrupt the parser's key extraction
    # (key="[Title", val="hook](file.md)") and shadow clean TOPIC_QA answers
    # via first-seen dedup. Real content lives in the per-topic files.
    auto_mem = CLAWD / "memory" / "auto-memory"
    if auto_mem.exists():
        for f in sorted(auto_mem.glob("*.md")):
            if f.name == "MEMORY.md":
                continue
            sources.append(f)

    pairs: list[tuple[str, str]] = []
    seen_q: set[str] = set()

    for src in sources:
        if not src.exists():
            print(f"⚠️  missing {src.name}, skipping")
            continue
        text = src.read_text(encoding="utf-8")
        new_pairs = parse_markdown(text)
        kept_here = 0
        for q, a in new_pairs:
            if q in seen_q:
                continue
            seen_q.add(q)
            pairs.append((q, a))
            kept_here += 1
        print(f"  {src.name}: +{kept_here} (cumulative {len(pairs)})")

    # Always append the hand-curated persona block last — these win on
    # collisions because they were appended last and we dedup on first-seen.
    persona_kept = 0
    for q, a in PERSONA_QA:
        if q in seen_q:
            continue
        seen_q.add(q)
        pairs.append((q, a))
        persona_kept += 1
    print(f"  PERSONA_QA: +{persona_kept}")

    # Topic Q&A — phase 5 cache pairs, ~60 hand-curated technical Q&As
    # across 8-9 high-value topics. Each gets exposed multiple times in
    # different phrasings so the model generalises beyond exact-prefix
    # matching. Appended last so they get the latest add-position
    # priority on collision.
    topic_kept = 0
    for q, a in TOPIC_QA:
        if q in seen_q:
            continue
        seen_q.add(q)
        pairs.append((q, a))
        topic_kept += 1
    print(f"  TOPIC_QA: +{topic_kept}")

    # Phase 7 step 1: SOUL Q&A — inner narrative content from SOUL.md.
    # Goes BEFORE dialogues so it's appended early enough to win on
    # collisions with PERSONA_QA / TOPIC_QA (it's allowed to override
    # because SOUL answers are richer / more aligned with "really
    # being Nami").
    try:
        from soul_qa import SOUL_QA
    except ImportError:
        SOUL_QA = []
    soul_kept = 0
    soul_overrode = 0
    for q, a in SOUL_QA:
        if q in seen_q:
            for i, (qq, _) in enumerate(pairs):
                if qq == q:
                    pairs[i] = (q, a)
                    break
            soul_overrode += 1
        else:
            seen_q.add(q)
            pairs.append((q, a))
        soul_kept += 1
    print(f"  SOUL_QA: +{soul_kept} (incl. {soul_overrode} overrides)")

    # Phase 6 self-distillation — chained multi-turn dialogues.
    # Each dialogue collapses to one Q-flavoured chunk: q1 with the
    # answer being a1 plus the rest of the conversation chained in.
    # HYP12 tried OVERRIDE on collision and regressed exact-prefix
    # accuracy (Extended persona 10/10 → 8/10). HYP13: skip on collision
    # — preserves the canonical single-turn answer and only adds the
    # non-colliding dialogues as net-new training signal.
    try:
        from dialogues import DIALOGUES
    except ImportError:
        DIALOGUES = []
    # HYP28-30 (Phase 9): progressive-context dialogue chunks tagged with
    # weight=5.0 for HYP30 weighted-loss training. Single-turn chunks
    # default weight=1.0. The weight is emitted to JSONL for train.py
    # to pick up at corpus-load time.
    dialogue_skipped_first = 0
    dialogue_turn_chunks = 0
    weighted = []  # list[float] aligned with pairs
    weighted.extend([1.0] * len(pairs))  # all single-turn chunks so far
    for d in DIALOGUES:
        if not d:
            continue
        history = ""
        first_emitted = False
        for role, text in d:
            if role == "U":
                history += (f"{text}？" if history == "" else f" {text} ")
            else:  # role == "N"
                q_so_far = history.rstrip()
                if not first_emitted:
                    first_emitted = True
                    # HYP91: the collision guard had a hole. The line above builds
                    # the first turn as f"{text}？", but `text` already ends in
                    #「？」, so a first turn emits 「X？？」 while the canonical
                    # single-turn row is 「X？」. Exact-match lookup therefore never
                    # fired, and 24 dialogue chunks shadowed a canonical question —
                    # 15 of them teaching a DIFFERENT answer for what is, after one
                    # token, the same prompt. Examples:
                    #   Nami 是 chatbot 嗎？  「不是 我是有歷史的Nami」
                    #                    vs  「不是 我是有歷史的 Nami」   (one space)
                    #   mmt4d是什麼？        「…把矩陣乘切 register-fit 小塊」
                    #                    vs  「matmul-matmul-2D 4D資料佈局」 (truncated)
                    # Two near-identical prompts with near-identical-but-different
                    # targets is direct gradient conflict; at 736K params the model
                    # emits a blend (observed: 「matmul-？資料佈%^ 歷史的Nami」).
                    # This restores HYP13's stated rule — skip on collision, keep the
                    # canonical single-turn answer — by detecting the collision it
                    # was always meant to catch. Longer multi-turn chunks
                    # (「妳是誰？？Nami 做什麼的？」) do not end in ？？ and are
                    # unaffected: they remain net-new training signal.
                    q_collapsed = re.sub(r"？{2,}$", "？", q_so_far)
                    if q_so_far in seen_q or q_collapsed in seen_q:
                        dialogue_skipped_first += 1
                        history += text
                        continue
                    seen_q.add(q_so_far)
                pairs.append((q_so_far, text))
                weighted.append(DIALOGUE_WEIGHT)  # HYP30: dialogue chunks up-weighted
                history += text
                dialogue_turn_chunks += 1
    print(f"  DIALOGUES → {dialogue_turn_chunks} per-turn chunks "
          f"({dialogue_skipped_first} first-turn skipped on collision, weight=5.0)")

    # Curated Q&A files (teacher answers, AI-news Q&A, ...) in
    # <clawd>/memory/nami-lm-corpus/*.jsonl, one {"q", "a", ...} per line.
    # Added like dialogue chunks: same {"q","a","w"} rows at DIALOGUE_WEIGHT.
    # Extra fields (why, src) are dropped: the corpus is question -> answer
    # only. A curated question that already exists replaces the old answer
    # instead of adding a second, conflicting target (see HYP91 above).
    # Opt-in files (corpus_files.OPT_IN, e.g. NAMI_TEACHER=1) are skipped
    # unless their env switch is on.
    from corpus_files import OPT_IN, curated_files, read_qa
    n_cur = n_bad = n_replaced = 0
    corpus_dir = CLAWD / "memory" / "nami-lm-corpus"
    for name, var in OPT_IN.items():
        on = any(p.name == name for p in curated_files(corpus_dir))
        print(f"  {var}={'1' if on else '0'} → {name} {'included' if on else 'skipped'}")
    for path in curated_files(corpus_dir):
        rows, bad = read_qa(path)
        n_bad += bad
        for q, a in rows:
            if q in seen_q:
                keep = [k for k, (pq, _) in enumerate(pairs) if pq != q]
                n_replaced += len(pairs) - len(keep)
                pairs = [pairs[k] for k in keep]
                weighted = [weighted[k] for k in keep]
            seen_q.add(q)
            pairs.append((q, a))
            weighted.append(DIALOGUE_WEIGHT)
            n_cur += 1
    print(f"  nami-lm-corpus → {n_cur} curated pairs (weight={DIALOGUE_WEIGHT}, "
          f"{n_replaced} older answers replaced, {n_bad} malformed rows skipped)")

    # Identity (2026-12-15, Ryan): the model is nami-lm; Nami is her teacher.
    # Older sources answer "who are you" as Nami ("妳是誰？"→"Nami", dialogue
    # chunks like "妳是誰？？Nami 做什麼的？"), which pulled "妳是誰？" toward
    # "Nami 做什麼的…". A pair whose question IS a who-are-you question gets the
    # curated nami-lm answer; a multi-turn chunk that starts with one (and so
    # carries the old "Nami" answer in its history) is dropped. Questions about
    # Nami herself (Nami是誰？ …) are untouched.
    id_answer = next((a for q, a in pairs if q == "妳是誰？"), None)
    n_id_fixed = n_id_dropped = 0
    if id_answer:
        keep = []
        for k, (q, a) in enumerate(pairs):
            first, _, rest = q.partition("？")
            if _IDENTITY_Q.fullmatch(first.strip()):
                if rest.strip("？ "):
                    n_id_dropped += 1
                    continue
                if a != id_answer:
                    pairs[k] = (q, id_answer)
                    n_id_fixed += 1
            keep.append(k)
        pairs = [pairs[k] for k in keep]
        weighted = [weighted[k] for k in keep]
    print(f"  identity → {n_id_fixed} who-are-you answers set to nami-lm, "
          f"{n_id_dropped} multi-turn chunks built on the old answer dropped")

    # Exam hold-out: one paraphrase per teacher topic is never trained on,
    # so exam.py measures generalisation (see exam.holdout()).
    import exam
    held = exam.holdout(exam.teacher_rows(CLAWD))
    # exam.holdout_collides also matches after exam._plain (妳→你, no punctuation
    # or spaces): the old exact key let 謝謝你 (held-out 謝謝妳) and Ryan是做什麼的？？ (held-out
    # Ryan 是做什麼的) through into every corpus up to 2026-12-16.
    keep = [k for k, (q, _) in enumerate(pairs) if not exam.holdout_collides(q)]
    print(f"  exam hold-out → {len(pairs) - len(keep)} rows removed "
          f"({len(held)} held-out questions)")
    pairs = [pairs[k] for k in keep]
    weighted = [weighted[k] for k in keep]
    # Exam v2 hold-out (2026-12-16): drop rows whose question equals or nearly
    # equals an exam v2 question (exam.v2_collides, the same test as
    # `exam.py --v2 --check`), so v2 never measures memorisation.
    keep = [k for k, (q, _) in enumerate(pairs) if not exam.v2_collides(q)]
    print(f"  exam v2 hold-out → {len(pairs) - len(keep)} rows removed")
    pairs = [pairs[k] for k in keep]
    weighted = [weighted[k] for k in keep]

    total_bytes = sum(len(q.encode("utf-8")) + len(a.encode("utf-8"))
                      for q, a in pairs)
    print(f"\nTotal: {len(pairs)} Q&A pairs, "
          f"{total_bytes:,} bytes ({total_bytes / 1024:.1f} KB)")

    # Plain-text sentences: one row {"text", "w"} per line. A line ending in a
    # question mark is joined with the next line (its answer), so a question
    # is never trained as a complete text on its own. Lines starting with a
    # held-out exam question are skipped.
    texts = []
    for path in curated_files(corpus_dir, "*.txt") if DAILY else []:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
                 if ln.strip()]
        k = 0
        while k < len(lines):
            t = lines[k]
            if t.endswith(("？", "?")) and k + 1 < len(lines):
                t += lines[k + 1]
                k += 1
            k += 1
            if any(t.startswith(h) for h in held):
                continue
            texts.append(t)
    # NAMI_REPLAY=<txt>:<n>: n random lines of a sentence file (stage-2 replay).
    if os.environ.get("NAMI_REPLAY"):
        import random
        rpath, rn = os.environ["NAMI_REPLAY"].rsplit(":", 1)
        rlines = [ln.strip() for ln in Path(rpath).read_text(encoding="utf-8").splitlines()
                  if ln.strip()]
        rep = random.Random(0).sample(rlines, min(int(rn), len(rlines)))
        texts += [t for t in rep if not any(t.startswith(h) for h in held)]
        print(f"  replay → {len(rep)} lines from {rpath}")
    print(f"  plain text → {len(texts)} rows (weight={TEXT_WEIGHT}, "
          f"NAMI_DAILY={'1' if DAILY else '0'})")

    # Privacy (2026-12-16): never write a row that points at a private file or
    # carries personal data (privacy.py), whatever memory file it came from.
    from privacy import is_private
    n_priv = sum(is_private(t) for t in texts) + sum(is_private(q, a) for q, a in pairs)
    texts = [t for t in texts if not is_private(t)]
    n_v2 = sum(exam.v2_collides(t) for t in texts)
    texts = [t for t in texts if not exam.v2_collides(t)]
    print(f"  exam v2 hold-out → {n_v2} plain-text rows removed")
    kept = [(p, w) for p, w in zip(pairs, weighted) if not is_private(*p)]
    pairs, weighted = [p for p, _ in kept], [w for _, w in kept]
    print(f"  privacy → {n_priv} rows removed")

    with open(OUT, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t, "w": TEXT_WEIGHT}, ensure_ascii=False) + "\n")
        for (q, a), w in zip(pairs, weighted):
            row = {"q": q, "a": a}
            if w != 1.0:
                row["w"] = w  # HYP30: optional per-chunk loss weight
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"📝 wrote {OUT}")


if __name__ == "__main__":
    main()
