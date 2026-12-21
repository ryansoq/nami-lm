#!/usr/bin/env python3
"""Fluency score for free writing (2026-12-16).

QA has scores (eval.py, exam.py); free writing ("海裡有什麼？" ->
"廁所在走熱的書。") was graded by hand. This puts one 0-100 number on it.

    python fluency.py runs/best                 # score a checkpoint (CPU only)
    python fluency.py runs/best runs/e6-mix     # several, same prompts and seed
    python fluency.py --sanity                  # real vs shuffled held-out stories
    python fluency.py --check                   # prompts / exam items vs reference corpus
    python fluency.py --record runs/best        # also append to runs/fluency.jsonl (dashboard)

Prints a few samples, then one `fluency_summary={...}` JSON line per
checkpoint (nightly.py greps it).

Reference LM: a character 4-gram with interpolated Kneser-Ney (discount
0.75), trained on the cleaned TinyStories-zh slice
(data/tinystories_zh/stories_zh_tw.jsonl, every HOLDOUT_EVERY-th story held
out for --sanity) plus the templated everyday sentences in
data/gen_sentences.txt. Never on nami-lm's outputs. Sentences that start with
one of the PROMPTS or contain an exam question are dropped, so neither the
prompts nor the exam is in the reference data. The model is cached in
data/cache/ (keyed by the source files' sizes and mtimes).

Sampling: for each of the 30 PROMPTS, N_PER_PROMPT continuations from the
checkpoint on CPU: temperature 0.8, top-k 20, no repetition penalty (so the
repetition metric measures the model, not the decoder), stop at the EOS
marker or after 40 new tokens, numpy RandomState(seed) with seed 1234.

Metrics over the continuations (prompt excluded):
  ppl       per-char perplexity under the reference LM, pooled:
            exp(total NLL / total chars), each continuation conditioned on its
            prompt. An empty continuation counts as EMPTY_CHARS (5) chars at
            per-char perplexity PPL_BAD.
  distinct2 unique char bigrams / all char bigrams, pooled over all samples.
  rep       mean over samples of the share of char bigrams that already
            occurred earlier in the same sample (1.0 for an empty one).
  punct     share of samples whose continuation ends in 。！？!?… (a closing
            」』） after it is allowed).

Score (0-100):
  s_ppl  = clip((ln PPL_BAD - ln ppl) / (ln PPL_BAD - ln PPL_GOOD), 0, 1)
  s_dist = clip(distinct2 / DIST_GOOD, 0, 1)
  s_rep  = 1 - clip(rep / REP_BAD, 0, 1)
  fluency = 100 * (0.55 s_ppl + 0.15 s_dist + 0.15 s_rep + 0.15 punct)
with PPL_GOOD 25, PPL_BAD 1500, DIST_GOOD 0.6, REP_BAD 0.3. The anchors come
from --sanity: held-out TinyStories lines (first 3 chars as the prompt)
score ppl 36 / fluency 91, their character-shuffled copies ppl ~3800 /
fluency 31.

Limit: a 4-gram only sees local character transitions. It catches broken
text (shuffles, English/markup junk, loops) but not plausible-sounding word
salad, so read the samples next to the number.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

PROMPTS = (
    "今天天氣", "因為下雨", "海裡有", "我喜歡", "小明去",
    "早上起床", "媽媽說", "我們一起", "晚上的時候", "小貓在",
    "下課以後", "爸爸買了", "公園裡", "我覺得", "如果明天",
    "她很高興", "老師告訴我們", "天空中", "肚子餓了", "我的朋友",
    "他打開門", "冬天來了", "小狗跑到", "放學回家", "我最喜歡的",
    "雨停了", "週末我們", "奶奶做了", "森林裡住著", "看到大海",
)
N_PER_PROMPT = 2
SEED = 1234
TEMPERATURE = 0.8
TOP_K = 20
MAX_NEW = 40
EOS = "∎"

ORDER = 4
DISCOUNT = 0.75
BOS, END = "\x02", "\x03"
HOLDOUT_EVERY = 50          # story i with i % 50 == 0 is held out
REF_MAX_CHARS = 4_000_000   # TinyStories chars used for the reference LM

PPL_GOOD, PPL_BAD = 25.0, 1500.0
DIST_GOOD, REP_BAD = 0.6, 0.3
EMPTY_CHARS = 5  # an empty continuation counts as 5 chars at ppl PPL_BAD, rep 1
WEIGHTS = {"ppl": 0.55, "distinct2": 0.15, "rep": 0.15, "punct": 0.15}
END_PUNCT = "。！？!?…"
CLOSERS = "」』）)\"'"
SENT_SPLIT = re.compile(r"(?<=[。！？!?])")


def data_dir() -> Path:
    return Path(os.environ.get("NAMI_DATA_DIR", HERE / "data"))


# --------------------------------------------------------------------------
# Reference LM: character n-gram, interpolated Kneser-Ney
# --------------------------------------------------------------------------
class CharKN:
    def __init__(self, texts, order: int = ORDER, discount: float = DISCOUNT):
        self.n, self.d = order, discount
        top = Counter()
        pad = BOS * (order - 1)
        for t in texts:
            s = pad + t + END
            for i in range(len(s) - order + 1):
                top[s[i:i + order]] += 1
        # counts[k]: highest order (k = n) raw counts, lower orders
        # continuation counts N1+(. g) (number of distinct left contexts).
        self.counts = {order: dict(top)}
        for k in range(order - 1, 0, -1):
            c = Counter(g[1:] for g in self.counts[k + 1])
            self.counts[k] = dict(c)
        self.ctx_total, self.ctx_types = {}, {}
        for k, c in self.counts.items():
            tot, typ = defaultdict(int), defaultdict(int)
            for g, v in c.items():
                tot[g[:-1]] += v
                typ[g[:-1]] += 1
            self.ctx_total[k], self.ctx_types[k] = dict(tot), dict(typ)
        self.vocab = {g for g in self.counts[1]}
        self.V = len(self.vocab) + 1  # + unknown

    def prob(self, ctx: str, ch: str) -> float:
        ctx = (BOS * (self.n - 1) + ctx)[-(self.n - 1):] if self.n > 1 else ""
        # unigram (continuation) with an add-one floor for unseen chars
        c1, t1 = self.counts[1], self.ctx_total[1].get("", 0)
        p = (c1.get(ch, 0) + 1.0) / (t1 + self.V)
        for k in range(2, self.n + 1):
            h = ctx[len(ctx) - (k - 1):]
            tot = self.ctx_total[k].get(h)
            if not tot:
                continue  # unseen context: keep the lower-order estimate
            c = self.counts[k].get(h + ch, 0)
            lam = self.d * self.ctx_types[k][h] / tot
            p = max(c - self.d, 0.0) / tot + lam * p
        return p

    def nll(self, text: str, context: str = "") -> tuple[float, int]:
        """Total negative log-prob (nats) of text's chars given context."""
        tot, ctx = 0.0, context
        for ch in text:
            tot -= math.log(self.prob(ctx, ch))
            ctx = (ctx + ch)[-(self.n - 1):]
        return tot, len(text)


def exam_questions() -> list[str]:
    """Exam questions (v1 FIXED + teacher items, v2 if present), stripped."""
    qs = []
    try:
        import exam
        try:
            qs += [q for q, _kw, _k in exam.items()]
        except Exception:
            qs += [q for q, _ in exam.FIXED]
    except Exception:
        pass
    try:
        import exam2_items
        qs += [it[0] for it in exam2_items.all_items()]
    except Exception:
        pass
    return sorted({q.strip().rstrip("？?！!。") for q in qs if len(q.strip()) >= 3})


def keep_sentence(s: str, exam_qs) -> bool:
    if any(s.startswith(p) for p in PROMPTS):
        return False
    return not any(q in s for q in exam_qs)


def story_lines(path: Path):
    """(index, line) for every non-empty line of every story."""
    with open(path, encoding="utf-8") as f:
        for i, row in enumerate(f):
            try:
                text = json.loads(row)["text"]
            except (ValueError, KeyError):
                continue
            for line in text.split("\n"):
                line = line.strip()
                if line:
                    yield i, line


def reference_texts(ddir: Path | None = None, max_chars: int = REF_MAX_CHARS):
    ddir = ddir or data_dir()
    exam_qs = exam_questions()
    out, n = [], 0
    stories = ddir / "tinystories_zh" / "stories_zh_tw.jsonl"
    if stories.exists():
        for i, line in story_lines(stories):
            if i % HOLDOUT_EVERY == 0:
                continue
            for s in SENT_SPLIT.split(line):
                if s and keep_sentence(s, exam_qs):
                    out.append(s)
                    n += len(s)
            if n >= max_chars:
                break
    daily = ddir / "gen_sentences.txt"
    if daily.exists():
        for line in daily.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and keep_sentence(line, exam_qs):
                out.append(line)
    return out


def held_out_lines(ddir: Path | None = None, limit: int = 300):
    stories = (ddir or data_dir()) / "tinystories_zh" / "stories_zh_tw.jsonl"
    out = []
    for i, line in story_lines(stories):
        if i % HOLDOUT_EVERY == 0 and 12 <= len(line) <= 60:
            out.append(line)
            if len(out) >= limit:
                break
    return out


def load_reference(ddir: Path | None = None) -> CharKN:
    ddir = ddir or data_dir()
    srcs = [ddir / "tinystories_zh" / "stories_zh_tw.jsonl", ddir / "gen_sentences.txt"]
    srcs = [p for p in srcs if p.exists()]
    if not srcs:
        raise SystemExit(f"fluency: no reference data under {ddir} "
                         "(data/tinystories_zh/stories_zh_tw.jsonl, data/gen_sentences.txt)")
    sig = json.dumps([[p.name, p.stat().st_size, int(p.stat().st_mtime)] for p in srcs]
                     + [ORDER, DISCOUNT, HOLDOUT_EVERY, REF_MAX_CHARS, PROMPTS,
                        exam_questions()], ensure_ascii=False)
    key = hashlib.md5(sig.encode("utf-8")).hexdigest()[:12]
    cache = HERE / "data" / "cache" / f"fluency_ref2_{key}.pkl"
    if cache.exists():
        lm = CharKN.__new__(CharKN)  # plain-dict state: no class path in the pickle
        with open(cache, "rb") as f:
            lm.__dict__.update(pickle.load(f))
        return lm
    lm = CharKN(reference_texts(ddir))
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(lm.__dict__, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache)
    return lm


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def bigrams(s: str) -> list[str]:
    return [s[i:i + 2] for i in range(len(s) - 1)]


def distinct2(conts) -> float:
    bg = [b for c in conts for b in bigrams(c)]
    return len(set(bg)) / len(bg) if bg else 0.0


def rep_rate(s: str) -> float:
    bg = bigrams(s)
    if not bg:
        return 0.0
    seen, rep = set(), 0
    for b in bg:
        rep += b in seen
        seen.add(b)
    return rep / len(bg)


def ends_sentence(s: str) -> bool:
    s = s.rstrip().rstrip(CLOSERS)
    return bool(s) and s[-1] in END_PUNCT


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def combine(ppl: float, dist: float, rep: float, punct: float) -> float:
    s_ppl = clip01((math.log(PPL_BAD) - math.log(ppl))
                   / (math.log(PPL_BAD) - math.log(PPL_GOOD)))
    s = (WEIGHTS["ppl"] * s_ppl + WEIGHTS["distinct2"] * clip01(dist / DIST_GOOD)
         + WEIGHTS["rep"] * (1 - clip01(rep / REP_BAD)) + WEIGHTS["punct"] * punct)
    return round(100 * s, 1)


def score_samples(lm: CharKN, pairs) -> dict:
    """pairs: [(prompt, continuation)] -> metrics + 0-100 fluency."""
    if not pairs:
        raise ValueError("no samples")
    nll = chars = 0.0
    for p, c in pairs:
        if c:
            a, b = lm.nll(c, p)
        else:  # nothing written: as bad as EMPTY_CHARS chars of noise
            a, b = EMPTY_CHARS * math.log(PPL_BAD), EMPTY_CHARS
        nll += a
        chars += b
    ppl = math.exp(nll / chars)
    conts = [c for _, c in pairs]
    dist = distinct2(conts)
    rep = sum(rep_rate(c) if c else 1.0 for c in conts) / len(conts)
    punct = sum(ends_sentence(c) for c in conts) / len(conts)
    return {"fluency": combine(ppl, dist, rep, punct), "ppl": round(ppl, 1),
            "distinct2": round(dist, 3), "rep": round(rep, 3),
            "punct": round(punct, 3), "n_samples": len(pairs),
            "mean_chars": round(sum(map(len, conts)) / len(conts), 1)}


def shuffled(text: str, rng: random.Random) -> str:
    chars = list(text)
    rng.shuffle(chars)
    return "".join(chars)


def split_prompt(line: str, k: int = 3) -> tuple[str, str]:
    return line[:k], line[k:]


# --------------------------------------------------------------------------
# Sampling from a checkpoint (CPU)
# --------------------------------------------------------------------------
def sample(model_dir: Path, prompts=PROMPTS, n_per_prompt: int = N_PER_PROMPT,
           seed: int = SEED, temperature: float = TEMPERATURE, top_k: int = TOP_K,
           max_new: int = MAX_NEW) -> list[tuple[str, str]]:
    os.environ["NAMI_DEVICE"] = "cpu"  # never touch the GPU
    import numpy as np
    sys.path.insert(0, str(HERE))
    from train import load_checkpoint

    model, tok = load_checkpoint(model_dir)  # LM-02: fingerprint-checked
    eos = getattr(tok, "token2id", {}).get(EOS)  # BPETokenizer has no token2id
    rng = np.random.RandomState(seed)
    out = []
    for p in prompts:
        base = tok.encode(p)
        for _ in range(n_per_prompt):
            ids = list(base)
            for _ in range(max_new):
                if len(ids) >= model.max_seq_len or not ids:
                    break
                logits = np.asarray(model.forward(ids).data[-1], dtype=np.float64)
                logits = logits / max(temperature, 1e-6)
                if 0 < top_k < len(logits):
                    cut = np.partition(logits, -top_k)[-top_k]
                    logits = np.where(logits >= cut, logits, -np.inf)
                e = np.exp(logits - logits.max())
                nxt = int(rng.choice(len(e), p=e / e.sum()))
                if nxt == eos:
                    break
                ids.append(nxt)
            out.append((p, tok.decode(ids[len(base):]).split(EOS)[0]))
    return out


def score_checkpoint(model_dir: Path, lm: CharKN | None = None, **kw) -> dict:
    lm = lm or load_reference()
    pairs = sample(Path(model_dir), **kw)
    r = score_samples(lm, pairs)
    r["dir"] = str(model_dir)
    r["examples"] = {p: c for p, c in pairs[::N_PER_PROMPT][:6]}
    return r


def sanity(lm: CharKN, ddir: Path | None = None) -> dict:
    lines = held_out_lines(ddir)
    rng = random.Random(0)
    real = [split_prompt(l) for l in lines]
    shuf = [(p, shuffled(c, rng)) for p, c in real]
    return {"real": score_samples(lm, real), "shuffled": score_samples(lm, shuf)}


def check(lm_texts=None) -> list[str]:
    """Prompts or exam questions found in the reference corpus (should be [])."""
    texts = lm_texts if lm_texts is not None else reference_texts()
    bad = [p for p in PROMPTS if any(t.startswith(p) for t in texts)]
    qs = exam_questions()
    bad += [q for q in qs if any(q in t for t in texts)]
    return bad


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    ap = argparse.ArgumentParser(description="free-writing fluency score")
    ap.add_argument("dirs", nargs="*", help="checkpoint dirs (model_weights.json + tokenizer_vocab.json)")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--record", nargs="?", const=str(HERE / "runs" / "fluency.jsonl"),
                    help="append each score to this jsonl (default runs/fluency.jsonl), "
                         "shown by dashboard.py")
    a = ap.parse_args()
    if a.check:
        bad = check()
        print("check: clean" if not bad else f"check: in reference corpus: {bad}")
        return 1 if bad else 0
    lm = load_reference()
    if a.sanity:
        r = sanity(lm)
        print(f"sanity_summary={json.dumps(r, ensure_ascii=False)}")
    for d in a.dirs:
        r = score_checkpoint(Path(d), lm, seed=a.seed)
        if not a.quiet:
            for p, c in r["examples"].items():
                print(f"  {p} → {c}")
            print(f"📊 Fluency {r['fluency']}/100  ppl {r['ppl']}  distinct2 {r['distinct2']}"
                  f"  rep {r['rep']}  punct {r['punct']}  [{d}]")
        print(f"fluency_summary={json.dumps(r, ensure_ascii=False)}", flush=True)
        if a.record:
            import time
            rec = {"ts": time.strftime("%Y-%m-%d %H:%M"), "name": Path(d).resolve().name,
                   **{k: v for k, v in r.items() if k != "examples"}}
            Path(a.record).parent.mkdir(parents=True, exist_ok=True)
            with open(a.record, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if not a.dirs and not a.sanity:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
