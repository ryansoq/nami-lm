#!/usr/bin/env python3
"""
nami-lm phase 0 trainer.

Forks autochat's GPTMini architecture (proven 92/92 acc, bpb 0.0988
on the 92 QA corpus) and swaps the hardcoded TRAINING_DATA for
data/phase0_corpus.jsonl produced by extract_corpus.py.

Authors: Ryan & Nami ✨

Usage:
    python3 extract_corpus.py     # build the corpus first
    python3 train.py              # train (default 200 epochs)
    python3 train.py --auto       # autoresearch mode (20-min budget)
    python3 train.py --probe      # ask the trained model 5 persona Qs
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

# numpy-grad — array-level autograd in pure NumPy
# https://github.com/ryansoq/numpy-grad
# It is not pip-installable, so look for a checkout: $NUMPY_GRAD_PATH, then
# ./.deps/numpy-grad (created by setup_windows.ps1), then the old Linux layout.
for _ng in (os.environ.get("NUMPY_GRAD_PATH", ""),
            str(Path(__file__).parent / ".deps" / "numpy-grad"),
            str(Path.home() / "nami-backpack" / "projects" / "numpy-grad")):
    if _ng and (Path(_ng) / "numpy_grad").is_dir():
        if _ng not in sys.path:
            sys.path.insert(0, _ng)
        break
import numpy_grad
from numpy_grad import Tensor
from privacy import row_is_private

# Parameter dtype. float32 is ~2x faster than float64 with the same maths
# (10-min A/B: 26 vs 13 epochs). NAMI_DTYPE=float64 restores the old dtype.
# Set at import time so train.py, eval, chat, web_chat and openai_server all
# build and load the model in the same dtype.
_DTYPES = {"float32": np.float32, "float64": np.float64}
_dt = os.environ.get("NAMI_DTYPE", "float32").strip().lower()
if _dt not in _DTYPES:
    raise SystemExit(f"NAMI_DTYPE must be float32 or float64, got {_dt!r}")
DTYPE = _DTYPES[_dt]
numpy_grad.set_default_dtype(DTYPE)
from numpy_grad.nn import (
    AdamW,
    Embedding,
    GELU,
    LayerNorm,
    Linear,
    Module,
    MultiHeadAttention,
    RMSNorm,  # noqa: F401  (kept for HYP38/39 re-tries, see build comment)
    Sequential,
    SwiGLU,
    clip_grad_norm_,
    cross_entropy,
)


HERE = Path(__file__).parent


def weighted_lm_loss(logits, targets, seq_w):
    """LM-01: loss = mean_b(w_b * mean_t CE_bt), so each sequence's "w" (HYP30)
    scales its own gradient. Returns (loss, unweighted) where unweighted is the
    plain mean CE as a float (one download), for bpb logging comparable with
    earlier runs. Batches come from length buckets, so mean_t is over equal T:
    with all w equal to c this is exactly the old cross_entropy(...) * c."""
    if "reduction" not in __import__("inspect").signature(cross_entropy).parameters:
        raise RuntimeError(
            f"numpy-grad at {Path(numpy_grad.__file__).parent.parent} is too old: "
            "cross_entropy has no reduction= (needed for per-sequence weights, "
            "LM-01). Update the checkout or point NUMPY_GRAD_PATH at a newer one.")
    per_tok = cross_entropy(logits, targets, reduction="none")      # (B, T)
    # Equal T in a batch, so mean_bt(w_b * CE_bt) == mean_b(w_b * mean_t CE_bt);
    # one op fewer than reducing over t first.
    w = Tensor(np.asarray(seq_w, dtype=DTYPE).reshape(-1, *([1] * (per_tok.data.ndim - 1))))
    if per_tok.device == "cl":
        w = w.to("cl")
    loss = (per_tok * w).mean()
    d = per_tok.data
    host = np.asarray(d.to_host() if hasattr(d, "to_host") else d, dtype=np.float64)  # pyright: ignore[reportAttributeAccessIssue]
    return loss, float(host.mean())


def _gpu_visible() -> bool:
    """True if pyopencl is installed and some OpenCL platform has a GPU."""
    try:
        import pyopencl as cl  # pyright: ignore[reportMissingImports]  (optional dep)
        platforms = cl.get_platforms()
    except Exception:
        return False
    for p in platforms:
        try:
            if p.get_devices(device_type=cl.device_type.GPU):
                return True
        except Exception:   # this platform has no GPU (DEVICE_NOT_FOUND)
            pass
    return False


def training_device() -> str:
    """NAMI_DEVICE=cl|cpu for training. Default: cl when pyopencl sees a GPU.
    Only train() uses it; eval/chat/web_chat/openai_server stay on CPU and
    checkpoints are always written from host float32 arrays."""
    dev = os.environ.get("NAMI_DEVICE", "").strip().lower()
    if dev in ("", "auto"):
        return "cl" if DTYPE == np.float32 and _gpu_visible() else "cpu"
    if dev not in ("cl", "cpu"):
        raise SystemExit(f"NAMI_DEVICE must be cl or cpu, got {dev!r}")
    if dev == "cl" and DTYPE != np.float32:
        raise SystemExit("NAMI_DEVICE=cl needs NAMI_DTYPE=float32")
    return dev


QA_CORPUS = HERE / "data" / "phase0_qa.jsonl"
# Two-stage hooks (PRETRAIN_PLAN.md). All unset = the normal nightly run.
#   NAMI_CORPUS  train on this jsonl instead of data/phase0_qa.jsonl
#   NAMI_VOCAB   load this frozen tokenizer_vocab.json instead of building one
#   NAMI_INIT    start from this model_weights.json (same config and vocab)
#   NAMI_LR      peak learning rate (default 0.002)
if os.environ.get("NAMI_CORPUS"):
    QA_CORPUS = Path(os.environ["NAMI_CORPUS"])


def make_tokenizer(corpus):
    """BPE, else the frozen $NAMI_VOCAB, else a WordTokenizer built from corpus."""
    if USE_BPE:
        return BPETokenizer()
    if os.environ.get("NAMI_VOCAB"):
        return WordTokenizer.load(os.environ["NAMI_VOCAB"])
    return WordTokenizer(corpus)


def vocab_fingerprint(tok) -> str:
    """LM-02: sha256 of the tokenizer name + the ORDERED vocab. Equal size is
    not enough: [你,我,是] and [我,你,是] give 你 different IDs."""
    import hashlib
    vocab = getattr(tok, "vocab", None)
    if vocab is None:                      # BPE: no list to hash, size only
        vocab = f"<{tok.vocab_size} tokens>"
    blob = json.dumps({"name": getattr(tok, "name", type(tok).__name__), "vocab": vocab},
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def save_vocab(tok, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"name": "WordTokenizer", "vocab": tok.vocab,
                   "vocab_size": tok.vocab_size}, f, ensure_ascii=False)


def load_checkpoint(model_dir):
    """LM-02: the one way to load a checkpoint for inference / eval.

    Reads model_weights.json and the tokenizer_vocab.json saved next to it --
    never rebuilds the vocab from the corpus (IDs drift when the corpus
    changes). Weights saved since LM-02 carry a vocab fingerprint and a
    mismatch raises; older weights get a size check and a warning.
    Returns (model, tokenizer)."""
    import warnings
    d = Path(model_dir)
    weights = d / "model_weights.json"
    if not weights.exists():
        raise FileNotFoundError(f"{weights} missing -- train first, or point at a "
                                "checkpoint dir (model_weights.json + tokenizer_vocab.json)")
    if USE_BPE:
        tok = BPETokenizer()
    else:
        vocab_path = d / "tokenizer_vocab.json"
        if not vocab_path.exists():
            raise FileNotFoundError(
                f"{vocab_path} missing: these weights cannot be used without the "
                "tokenizer_vocab.json written next to them by the same training run "
                "(copy it from the run dir, e.g. runs/<label>/ or runs/best/). "
                "Rebuilding it from the corpus is refused because the IDs would drift.")
        tok = WordTokenizer.load(str(vocab_path))
    model = GPTMini.load(str(weights))
    if model.vocab_size != tok.vocab_size:
        raise ValueError(f"vocab size mismatch in {d}: weights {model.vocab_size}, "
                         f"tokenizer_vocab.json {tok.vocab_size}")
    meta = getattr(model, "tokenizer_meta", None)
    if meta and meta.get("fingerprint"):
        if meta["fingerprint"] != vocab_fingerprint(tok):
            raise ValueError(
                f"tokenizer_vocab.json in {d} does not match the vocab these weights "
                f"were trained with (fingerprint {meta['fingerprint'][:12]} vs "
                f"{vocab_fingerprint(tok)[:12]}): same size, different token order "
                "or tokenizer. Use the vocab file saved with the weights.")
    else:
        warnings.warn(f"{weights}: legacy checkpoint without a vocab fingerprint; "
                      "only the vocab size was checked", stacklevel=2)
    return model, tok
TOK_DIR = HERE / "tokenizer"

# HYP84: end-of-answer marker. Appended to every training sequence so the
# model learns to emit it at an answer's end; generate() stops on it.
EOS = "∎"

# Phase 1 evaluation: BPE infra ships and is lossless, but at the
# 18 KB phase-0 corpus most Chinese chars don't reach the merge
# frequency threshold and end up as 3 separate byte-tokens. That hurts
# bpb badly (+94% vs WordTokenizer). Defer activation to phase 2 when
# corpus is ≥ 100 KB and merges actually pay.
# Toggle to `True` to re-evaluate after corpus expansion.
USE_BPE = False


# =============================================================================
# Corpus + tokenizer
# =============================================================================
def load_corpus() -> tuple[list[str], list[float]]:
    """Load Q&A pairs from phase0_qa.jsonl. Returns (texts, weights).

    Each line in the JSONL may have an optional "w" field for per-chunk
    loss weight (HYP30). Default weight 1.0 if absent.
    """
    if not QA_CORPUS.exists():
        raise FileNotFoundError(
            f"{QA_CORPUS} missing — run `python3 synthesize_qa.py` first")
    out, weights = [], []
    with open(QA_CORPUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if row_is_private(d):  # privacy.py: old corpus copies included
                continue
            if "text" in d:  # plain sentence (daily-*.txt): no question
                out.append(f"{d['text'].strip()}{EOS}")
                weights.append(float(d.get("w", 1.0)))
                continue
            q, a = d["q"].strip(), d["a"].strip()
            q = q.rstrip("?？")
            # HYP84: append EOS marker so the model learns where an answer
            # ends → generate() can stop on it instead of rambling for a fixed
            # token count. '∎' (U+220E) never appears in answers; char-level
            # WordTokenizer makes it one token.
            out.append(f"{q}？{a}{EOS}")
            weights.append(float(d.get("w", 1.0)))
    return out, weights


class WordTokenizer:
    """Phase 0 tokenizer — same hybrid rule as autochat: ASCII alpha
    runs and digit runs become single tokens, everything else
    (Chinese, punctuation, whitespace) is char-level. Phase 1 replaces
    this with BPE.

    Constructor accepts either `texts=[...]` (build vocab from corpus)
    or `vocab=[...]` (use pre-built vocab — for inference against a
    saved checkpoint, see train.py:save vocab_path)."""

    def __init__(self, texts=None, vocab=None):
        if vocab is not None:
            self.vocab = list(vocab)
        else:
            all_tokens = set()
            for t in texts or []:
                all_tokens.update(self._tokenize(t))
            self.vocab = sorted(all_tokens)
        self.token2id = {t: i for i, t in enumerate(self.vocab)}
        self.id2token = {i: t for i, t in enumerate(self.vocab)}
        self.vocab_size = len(self.vocab)
        self.name = "WordTokenizer"

    @classmethod
    def load(cls, path):
        """Load a frozen vocab from JSON saved by train.py."""
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(vocab=d["vocab"])

    def _tokenize(self, text):
        tokens, i = [], 0
        while i < len(text):
            c = text[i]
            if c.isascii() and c.isalpha():
                j = i
                while j < len(text) and text[j].isascii() and text[j].isalpha():
                    j += 1
                tokens.append(text[i:j]); i = j
            elif c.isdigit():
                j = i
                while j < len(text) and text[j].isdigit():
                    j += 1
                tokens.append(text[i:j]); i = j
            else:
                tokens.append(c); i += 1
        return tokens

    def encode(self, text):
        return [self.token2id[t] for t in self._tokenize(text)
                if t in self.token2id]

    def decode(self, ids):
        return "".join(self.id2token[i] for i in ids if i in self.id2token)


class BPETokenizer:
    """Phase 1 tokenizer — wraps `tokenizer/bpe.BPE` with the same
    interface as WordTokenizer so train.py can use it interchangeably.

    Vocab size is fixed at training time (default 1024); this wrapper
    just exposes it via .vocab_size for the model constructor.
    """

    def __init__(self, texts=None):
        # `texts` is accepted for API parity with WordTokenizer but not
        # used — BPE is pre-trained via train_bpe.py.
        from tokenizer.bpe import BPE
        self._bpe = BPE.load(TOK_DIR)
        self.vocab_size = self._bpe.vocab_size
        self.name = "BPETokenizer"

    def encode(self, text):
        return self._bpe.encode(text)

    def decode(self, ids):
        return self._bpe.decode(ids)


# =============================================================================
# Model — fork of autochat's GPTMini
# =============================================================================
class TransformerBlock(Module):
    def __init__(self, d_model, d_ff, num_heads):
        # HYP21: bias=False on LN + MHA (per Stanford CS336 Lec 3 / huangserva).
        # SwiGLU was already bias-free; head + out_proj already bias-free.
        # HYP38/39 (REVERTed): tested RMSNorm here. At 670K params + 100KB
        # corpus the "free Llama2 swap" REGRESSED single-turn 47→36/51.
        # LayerNorm bias + mean-centering appear to help at small scale.
        # See journal — RMSNorm worth re-trying at d_model ≥ 256 / corpus ≥ 500KB.
        self.ln1 = LayerNorm(d_model, bias=False)
        self.mha = MultiHeadAttention(d_model, num_heads, bias=False)
        self.ln2 = LayerNorm(d_model, bias=False)
        self.ff = SwiGLU(d_model, d_ff)

    def forward(self, x):
        x = x + self.mha(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class GPTMini(Module):
    """Tiny GPT-1: token+pos embedding, N pre-norm TransformerBlocks
    with SwiGLU FFN, GELU MLP head, Linear out-projection."""

    # Set by load() from the checkpoint ("tokenizer" key, LM-02); None for
    # fresh models and pre-LM-02 weights. Declared so type checks see it.
    tokenizer_meta: dict | None = None

    def __init__(self, vocab_size, d_model=128, d_ff=384, num_heads=8,
                 num_layers=3, max_seq_len=128):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        self.token_emb = Embedding(vocab_size, d_model)
        self.pos_emb = Tensor(
            np.random.randn(max_seq_len, d_model) * 0.02, requires_grad=True)
        self.blocks = [TransformerBlock(d_model, d_ff, num_heads)
                       for _ in range(num_layers)]
        self.head = Sequential(Linear(d_model, d_ff, bias=False), GELU(),
                               Linear(d_ff, d_model, bias=False))
        # HYP22 (tied embeddings): out_proj weight is shared with token_emb.
        # Forward computes logits = x @ token_emb.weight.T directly. Saves
        # 345K params (vocab_size × d_model) — 34% of total model size.
        # No separate out_proj layer.
        self.out_proj = None

        # HYP2 (autochat) Xavier init alignment — sqrt(2/(in+out))
        self._apply_xavier_init_to_linears()

    def _apply_xavier_init_to_linears(self):
        def reinit(linear):
            in_d, out_d = linear.W.data.shape
            scale = np.sqrt(2.0 / (in_d + out_d))
            linear.W.data = (np.random.randn(in_d, out_d) * scale).astype(
                linear.W.data.dtype)
        reinit(self.head.layers[0]); reinit(self.head.layers[2])
        # HYP22: out_proj is tied with token_emb, no separate Linear to reinit
        for b in self.blocks:
            reinit(b.mha.Wq); reinit(b.mha.Wk); reinit(b.mha.Wv); reinit(b.mha.Wo)
            reinit(b.ff.w1);  reinit(b.ff.gate); reinit(b.ff.w2)

    def forward(self, token_ids):
        from numpy_grad.ops import embedding as _embed
        ids = np.asarray(token_ids, dtype=np.int64)
        single = ids.ndim == 1
        if single:
            ids = ids[None, :]
        B, T = ids.shape
        pos = _embed(self.pos_emb, np.arange(T, dtype=np.int64))
        x = self.token_emb(ids) + pos
        for block in self.blocks:
            x = block(x)
        x = self.head(x)
        # HYP22: tied output projection — share token_emb.weight (vocab, d_model).T
        logits = x @ self.token_emb.weight.transpose(1, 0)
        return logits.reshape(T, self.vocab_size) if single else logits

    def generate(self, token_ids, max_new=50, temperature=0.1,
                 rep_penalty=None, rep_window=None, eos_id=None):
        """HYP77: optional repetition penalty (inference-side lever).

        Greedy argmax loops easily at this scale ("Nami的AI夥伴跟Nami跟跟Nami")
        — exactly the degeneracy the strict eval penalizes. A CTRL-style
        repetition penalty divides the logit of any token seen in the last
        `rep_window` generated positions by `rep_penalty` (>1 discourages
        re-picking), applied BEFORE argmax. rep_penalty=None/1.0 → original
        behaviour. Tunable via NAMI_REP_PENALTY env so eval/web_chat share it.
        """
        if rep_penalty is None:
            # HYP77 KEEP: rep penalty broke the greedy-argmax strict-39 ceiling
            # (33→41). HYP82: on the persona-pure HYP81 model, the optimum is
            # 1.6 → strict 42 / any-hit 50 (both best). 1.2-1.4→41, 1.8/2.0→41,
            # 2.5→42 but any-hit drops to 49 (too aggressive). 1.6 is the peak.
            # Override via NAMI_REP_PENALTY.
            rep_penalty = float(os.environ.get("NAMI_REP_PENALTY", "1.6"))
        if rep_window is None:
            rep_window = int(os.environ.get("NAMI_REP_WINDOW", "12"))
        # HYP86: ignore EOS until the answer has at least this many tokens —
        # the EOS sometimes fires too early, cutting multi-clause answers
        # short (any-hit 50→47, soul-strong 19→17 in HYP84). 0 = honor EOS
        # immediately (HYP84 behavior).
        min_answer = int(os.environ.get("NAMI_MIN_ANSWER", "0"))
        ids = list(token_ids)
        n_prompt = len(ids)
        for _ in range(max_new):
            if len(ids) >= self.max_seq_len:
                break
            logits = self.forward(ids).data
            next_logits = logits[-1] / max(temperature, 1e-8)
            if rep_penalty and rep_penalty != 1.0:
                # penalise tokens generated in the recent window (not prompt)
                recent = ids[max(n_prompt, len(ids) - rep_window):]
                for t in set(recent):
                    if next_logits[t] > 0:
                        next_logits[t] /= rep_penalty
                    else:
                        next_logits[t] *= rep_penalty
            e = np.exp(next_logits - next_logits.max())
            probs = e / e.sum()
            nxt = int(np.argmax(probs))
            ids.append(nxt)
            # HYP84 stop at EOS; HYP86 only once answer ≥ min_answer tokens
            if (eos_id is not None and nxt == eos_id
                    and (len(ids) - n_prompt) >= min_answer):
                break
        return ids

    @property
    def param_count(self):
        return sum(p.data.size for p in self.parameters())

    # -----------------------------------------------------------------
    # Persistence — port of autochat's save/load
    # -----------------------------------------------------------------
    def save(self, path, tokenizer=None):
        state = {
            "config": {
                "vocab_size": self.vocab_size, "d_model": self.d_model,
                "d_ff": self.d_ff, "num_heads": self.num_heads,
                "num_layers": self.num_layers, "max_seq_len": self.max_seq_len,
            },
            "token_emb": self.token_emb.weight.data.tolist(),
            "pos_emb": self.pos_emb.data.tolist(),
            # HYP22: out_proj tied with token_emb — emit null when tied
            "out_proj": (self.out_proj.W.data.tolist()
                         if self.out_proj is not None else None),
            "head_w1": self.head.layers[0].W.data.tolist(),
            "head_w2": self.head.layers[2].W.data.tolist(),
            "blocks": [],
        }
        for b in self.blocks:
            # HYP21: handle bias=False (None values for beta/Wq_b/etc)
            # HYP38: RMSNorm has no .beta attribute (LayerNorm does) — use
            # getattr so save/load works against both norm types.
            def _opt(t):
                return t.data.tolist() if t is not None else None
            state["blocks"].append({
                "ln1_g": b.ln1.gamma.data.tolist(),
                "ln1_b": _opt(getattr(b.ln1, "beta", None)),
                "ln2_g": b.ln2.gamma.data.tolist(),
                "ln2_b": _opt(getattr(b.ln2, "beta", None)),
                "Wq": b.mha.Wq.W.data.tolist(),
                "Wk": b.mha.Wk.W.data.tolist(),
                "Wv": b.mha.Wv.W.data.tolist(),
                "Wo": b.mha.Wo.W.data.tolist(),
                "Wq_b": _opt(b.mha.Wq.b),
                "Wk_b": _opt(b.mha.Wk.b),
                "Wv_b": _opt(b.mha.Wv.b),
                "Wo_b": _opt(b.mha.Wo.b),
                "ff_w1": b.ff.w1.W.data.tolist(),
                "ff_gate": b.ff.gate.W.data.tolist(),
                "ff_w2": b.ff.w2.W.data.tolist(),
            })
        if tokenizer is not None:           # LM-02: pin the exact vocab
            state["tokenizer"] = {"name": getattr(tokenizer, "name", type(tokenizer).__name__),
                                  "vocab_size": tokenizer.vocab_size,
                                  "fingerprint": vocab_fingerprint(tokenizer)}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f)
        print(f"💾 Model saved to {path}")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
        cfg = state["config"]
        m = cls(**cfg)
        m.tokenizer_meta = state.get("tokenizer")   # None for pre-LM-02 weights
        # Checkpoints are JSON (float64 text); cast to the parameter dtype
        # so a float64-trained checkpoint loads fine into a float32 model.
        _dt = m.token_emb.weight.data.dtype
        _arr = lambda v: np.asarray(v, dtype=_dt)
        m.token_emb.weight.data = _arr(state["token_emb"])
        m.pos_emb.data = _arr(state["pos_emb"])
        # HYP22: out_proj null = tied with token_emb (no separate weight)
        if state.get("out_proj") is not None and m.out_proj is not None:
            m.out_proj.W.data = _arr(state["out_proj"])
        m.head.layers[0].W.data = _arr(state["head_w1"])
        m.head.layers[2].W.data = _arr(state["head_w2"])
        for b, st in zip(m.blocks, state["blocks"]):
            # HYP21: tolerate bias=None (loaded as null in JSON)
            def _maybe_set(target, key):
                v = st.get(key)  # noqa: B023  (called in this iteration only)
                if v is None or target is None:
                    return
                target.data = _arr(v)
            b.ln1.gamma.data = _arr(st["ln1_g"])
            _maybe_set(getattr(b.ln1, "beta", None), "ln1_b")
            b.ln2.gamma.data = _arr(st["ln2_g"])
            _maybe_set(getattr(b.ln2, "beta", None), "ln2_b")
            b.mha.Wq.W.data = _arr(st["Wq"])
            b.mha.Wk.W.data = _arr(st["Wk"])
            b.mha.Wv.W.data = _arr(st["Wv"])
            b.mha.Wo.W.data = _arr(st["Wo"])
            _maybe_set(b.mha.Wq.b, "Wq_b")
            _maybe_set(b.mha.Wk.b, "Wk_b")
            _maybe_set(b.mha.Wv.b, "Wv_b")
            _maybe_set(b.mha.Wo.b, "Wo_b")
            b.ff.w1.W.data = _arr(st["ff_w1"])
            b.ff.gate.W.data = _arr(st["ff_gate"])
            b.ff.w2.W.data = _arr(st["ff_w2"])
        print(f"📂 Model loaded from {path}")
        return m


# =============================================================================
# Training loop — mini-batch length-bucketed (autochat HYP5)
# =============================================================================
def compute_bpb(loss, tokenizer, texts):
    total_bytes = sum(len(t.encode("utf-8")) for t in texts)
    total_tokens = sum(len(tokenizer.encode(t)) for t in texts)
    avg = total_bytes / total_tokens if total_tokens > 0 else 1.0
    return loss / math.log(2) / avg


TIME_BUDGET = int(float(os.environ.get("NAMI_TIME_BUDGET_MIN", "240")) * 60)  # env override for short/nightly runs. HYP73 REVERT — back to 240 after d128/600min Chinchilla test confirmed capacity isn't the lever. Adaptive cosine (below) now spans the budget regardless. d96 + 240min + filtered corpus = HYP71 deployed baseline.


# Phase 0 persona probes — questions taken from synthesize_qa.py's
# PERSONA_QA list. The model must produce a completion that starts
# with the matching answer. (Phase 4 will turn this into the full
# eval framework.)
PERSONA_PROBES = [
    ("妳是誰？", "nami-lm"),  # 2026-12-15: Ryan named her nami-lm (Nami is her teacher)
    ("Nami是誰？", "厲害的"),
    ("Ryan是誰？", "Nami"),
    ("Kaspa是什麼？", "基於"),
    ("ClawX是什麼？", "Claude"),
]


def train(epochs: int = 200, lr: float = 0.002,
          time_budget: int | None = None):
    # Seed is env-tunable so the noise floor can be measured without editing
    # code. Default 42 = every HYP through HYP90. Changing ONLY this while
    # holding the corpus fixed isolates initialisation sensitivity, which a
    # corpus edit cannot do (a corpus edit changes vocab size → changes the
    # embedding shape → shifts every subsequent draw from the same seed).
    np.random.seed(int(os.environ.get("NAMI_SEED", "42")))

    print("=" * 60)
    print("🌊 nami-lm phase 0 trainer (numpy-grad backend)")
    print(f"🔧 numpy_grad: {Path(numpy_grad.__file__).parent.parent}")
    print("=" * 60)

    corpus, corpus_weights = load_corpus()
    n_weighted = sum(1 for w in corpus_weights if w != 1.0)
    print(f"📝 Corpus: {len(corpus)} chunks, "
          f"{sum(len(c.encode('utf-8')) for c in corpus):,} bytes "
          f"({n_weighted} weighted, HYP30)")

    if USE_BPE:
        tokenizer = BPETokenizer()
        print(f"📊 Vocab: {tokenizer.vocab_size} tokens (BPE — phase 1+)")
    else:
        tokenizer = make_tokenizer(corpus)
        print(f"📊 Vocab: {tokenizer.vocab_size} tokens (WordTokenizer — phase 0)")

    # Token-length stats so we know whether max_seq_len is sane.
    # Pair each encoded sequence with its corpus_weight (HYP30).
    encoded_w = [(tokenizer.encode(c), w)
                 for c, w in zip(corpus, corpus_weights)]
    encoded_w = [(ids, w) for ids, w in encoded_w if len(ids) >= 2]
    encoded = [ids for ids, _ in encoded_w]  # back-compat for stats below
    max_len = max(len(ids) for ids in encoded)
    median_len = sorted(len(ids) for ids in encoded)[len(encoded) // 2]
    print(f"📏 Seq len: median={median_len}, max={max_len}")

    # Cap max_seq_len so phase-0 epoch time stays ≤ autochat scale
    # NAMI_MAX_SEQ_LEN / NAMI_D_MODEL / NAMI_HEADS override the defaults below
    # (nightly experiments set them per run; the winner becomes the default).
    max_seq_len = min(max(max_len, 32), 64)
    if os.environ.get("NAMI_MAX_SEQ_LEN"):  # explicit context length
        max_seq_len = int(os.environ["NAMI_MAX_SEQ_LEN"])

    # Reverted to autochat HYP11 sweet spot after phase-3 d=128
    # experiment showed scaling up just under-fits at our compute
    # budget (Chinchilla math: more params without proportional
    # compute = worse). Phase 0 setup remains the floor.
    # 2026-12-15 exp8: d_model 128 / 8 heads + daily sentences KEPT (stable 45,
    # strict 47) and is runs/best, so the nightly trains this size by default.
    d_model, d_ff, num_heads, num_layers = 128, 256, 8, 4
    d_model = int(os.environ.get("NAMI_D_MODEL", d_model))
    num_heads = int(os.environ.get("NAMI_HEADS", num_heads))
    d_ff = int(os.environ.get("NAMI_D_FF", d_ff))
    num_layers = int(os.environ.get("NAMI_LAYERS", num_layers))
    assert d_model % num_heads == 0, (d_model, num_heads)  # HYP88 REVERT — d112 on CLEAN corpus still strict 41 < d96 42. 3rd confirmation (HYP55/72/73/88): scaling params hurts on this data-starved 113KB corpus regardless of cleanliness. d96 is the right size; capacity settled. Deployed = HYP87 d96 v0.5.1.0-weekly.
    model = GPTMini(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model, d_ff=d_ff, num_heads=num_heads,
        num_layers=num_layers, max_seq_len=max_seq_len,
    )
    if os.environ.get("NAMI_INIT"):  # stage 2: continue from saved weights
        init = GPTMini.load(os.environ["NAMI_INIT"])
        mine = (tokenizer.vocab_size, d_model, d_ff, num_heads, num_layers, max_seq_len)
        theirs = (init.vocab_size, init.d_model, init.d_ff, init.num_heads,
                  init.num_layers, init.max_seq_len)
        if mine != theirs:
            raise SystemExit(f"NAMI_INIT config {theirs} != this run {mine}")
        fp = (init.tokenizer_meta or {}).get("fingerprint")
        if fp and fp != vocab_fingerprint(tokenizer):
            raise SystemExit("NAMI_INIT weights were trained with a different vocab "
                             "order than this run's tokenizer (set NAMI_VOCAB to the "
                             "tokenizer_vocab.json saved with them)")
        model = init
        print(f"🔁 init from {os.environ['NAMI_INIT']}")
    if os.environ.get("NAMI_LR"):
        lr = float(os.environ["NAMI_LR"])
    print(f"⚙️  d_model={d_model} d_ff={d_ff} heads={num_heads} "
          f"layers={num_layers} lr={lr}")
    print(f"📊 Params: {model.param_count:,}")

    avg_bpt = sum(len(c.encode("utf-8")) for c in corpus) \
        / max(sum(len(ids) for ids in encoded), 1)
    print(f"📐 avg_bytes/token = {avg_bpt:.2f}")

    device = training_device()
    if device == "cl":
        numpy_grad.cl.enable("all")
        model.to("cl")   # in place; AdamW below then keeps m/v on the device
        print(f"🖥️  device: cl ({numpy_grad.cl.get_device()})")
    else:
        print("🖥️  device: cpu")

    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.02)  # HYP64 REVERT — wd 0.03→0.02 restore; weight_decay lever proven wrong family (HYP63 0.05 +8% bpb degraded, HYP64 0.03 strict 35 = -4 from HYP61's 39).

    # Truncate sequences over max_seq_len, keep weights aligned (HYP30)
    encoded_w = [(ids[:max_seq_len], w)
                 for ids, w in encoded_w if len(ids) >= 2]

    # Length-bucket batches (autochat HYP5). Each bucket holds (ids, w).
    BATCH_SIZE = 8  # HYP67 REVERT — batch 4 → strict 36 = -3 from HYP61's 39. Restore 8. Phase 10 ceiling locked at strict 39 (all 5 scale directions tried + reverted). Phase 11 will expand corpus instead of tweaking optimizer.
    length_buckets: dict[int, list[tuple[list[int], float]]] = {}
    for ids, w in encoded_w:
        length_buckets.setdefault(len(ids), []).append((ids, w))
    bucket_keys = sorted(length_buckets.keys())
    n_batches_per_epoch = sum(
        (len(length_buckets[L]) + BATCH_SIZE - 1) // BATCH_SIZE
        for L in bucket_keys
    )
    print(f"📦 batched: {len(bucket_keys)} length buckets, "
          f"~{n_batches_per_epoch} batches/epoch (size {BATCH_SIZE})")

    # E7d curriculum (2026-12-17, ideas.md 2026-12-16): with NAMI_CURRICULUM=1
    # the first third of the cosine epochs only sees the sequences whose answer
    # (tokens after the first ？; the whole text for plain sentences) is at most
    # the median answer length; after that every epoch uses everything, shuffled
    # as before. Off by default: the nightly is unchanged.
    curriculum_epochs, easy_buckets = 0, None
    if os.environ.get("NAMI_CURRICULUM") == "1":
        qmark = getattr(tokenizer, "token2id", {}).get("？")
        def _ans_len(ids):
            return len(ids) - ids.index(qmark) - 1 if qmark in ids else len(ids)
        lens = sorted(_ans_len(ids) for L in bucket_keys for ids, _ in length_buckets[L])
        median = lens[len(lens) // 2]
        easy_buckets = {}
        for L in bucket_keys:
            easy = [s for s in length_buckets[L] if _ans_len(s[0]) <= median]
            if easy:
                easy_buckets[L] = easy
        n_easy = sum(len(v) for v in easy_buckets.values())
        curriculum_epochs = -1  # set from expected_epochs below
        print(f"📚 curriculum: answers <= {median} tokens, {n_easy}/{len(lens)} sequences first")

    print("🏋️  Training...")
    start = time.time()
    warmup_epochs = 2
    # HYP44B: cosine schedule target = realistic epochs in budget.
    # Old: `time_budget / 7.0` → 1542 ep target at 180min budget. Way off:
    # actual reach is 30 ep at 4-layer / 22 ep at 3-layer. progress < 0.02
    # all training → cos ≈ 1 → lr stays flat at peak. No decay.
    # New: assume ~6 min/ep (4-layer; 3-layer ~5min). For 180min budget
    # → ~30 ep target. cosine actually decays late epochs to lr*0.5*(1+cos(π))
    # = 0 (clamped to lr*0.01). Matches Llama-style cosine to 10% of peak.
    expected_epochs = (
        min(epochs, max(20, int(time_budget / 240))) if time_budget else epochs)  # HYP71: 360→240 divisor extends cosine schedule. Initial estimate; HYP73 adaptive recompute below refines it from measured sec/epoch.
    # NAMI_COSINE_EPOCHS pins the cosine length directly. The formula above
    # assumed the 16-core Linux box (240 min -> 60 ep); on slower machines a
    # short budget would otherwise decay to the lr floor after ~20 ep.
    if os.environ.get("NAMI_COSINE_EPOCHS"):
        expected_epochs = min(epochs, int(os.environ["NAMI_COSINE_EPOCHS"]))
    print(f"📐 cosine target: {expected_epochs} epochs")
    if curriculum_epochs == -1:
        curriculum_epochs = max(1, expected_epochs // 3)
        print(f"📚 curriculum: easy half for epochs 0..{curriculum_epochs - 1}")
    _cosine_recomputed = False  # HYP73: recompute expected_epochs once after warmup

    avg_loss = float("inf")
    epoch = 0
    for epoch in range(epochs):
        if epoch < warmup_epochs:
            cur_lr = lr * (epoch + 1) / warmup_epochs
        else:
            progress = min(
                (epoch - warmup_epochs) / max(expected_epochs - warmup_epochs, 1),
                1.0)
            cur_lr = lr * 0.5 * (1 + np.cos(np.pi * progress))
        cur_lr = max(cur_lr, lr * 0.0001)  # HYP61: 0.001→0.0001 (another 10×) — HYP60 broke HYP57 ceiling with 1 decade lower; test if another decade gives another +1pp strict (compounding) or just diminishing returns.
        opt.lr = cur_lr

        total_loss = 0.0
        n_seqs = 0

        buckets_now = (easy_buckets if easy_buckets is not None
                       and epoch < curriculum_epochs else length_buckets)
        epoch_buckets = sorted(buckets_now.keys())
        np.random.shuffle(epoch_buckets)
        for L in epoch_buckets:
            seqs = buckets_now[L][:]  # list of (ids, w)
            np.random.shuffle(seqs)
            for i in range(0, len(seqs), BATCH_SIZE):
                batch = seqs[i:i + BATCH_SIZE]
                inputs = np.array([s[0][:-1] for s in batch], dtype=np.int64)
                targets = np.array([s[0][1:] for s in batch], dtype=np.int64)
                # HYP30 / LM-01: each sequence's own weight scales its
                # gradient (was: the batch's mean weight for everyone).
                opt.zero_grad()
                logits = model(inputs)
                loss, unweighted = weighted_lm_loss(
                    logits, targets, [s[1] for s in batch])
                loss.backward()
                clip_grad_norm_(model.parameters(), max_norm=0.5)
                opt.step()
                # Track UNWEIGHTED loss for bpb reporting (so bpb stays
                # comparable to prior HYPs)
                total_loss += unweighted * len(batch)
                n_seqs += len(batch)

        avg_loss = total_loss / max(n_seqs, 1)
        if device == "cl":
            # The pyopencl memory pool keeps every freed buffer for reuse, and
            # with 59 sequence lengths it piles up tens of thousands of cl_mem
            # blocks; each step then gets slower (16 -> 55 ms/step within 20
            # epochs on the gfx1032). Handing the held blocks back once per
            # epoch keeps it flat at ~16 ms/step (4-min A/B: 57 vs 22 epochs).
            numpy_grad.cl.get_device().pool.free_held()

        # HYP73 adaptive cosine (DISABLED after HYP74). The idea: measure
        # sec/epoch, set cosine to span COSINE_BUDGET_FRAC of the budget.
        # HYP74 disproved "longer cosine = better": at 0.92 frac the d96
        # cosine ran 239-ep and gave strict 37 — WORSE than HYP71's fixed
        # 60-ep (strict 38). Cosine length has an OPTIMUM (~60-ep for this
        # d96/152KB corpus), not a monotone benefit. The fixed
        # int(time_budget/240) formula above (= 60-ep at 240min) is the
        # proven sweet spot, so we keep it and skip the recompute.
        # COSINE_BUDGET_FRAC kept as an env knob for future big-model runs
        # that genuinely need a longer schedule (d128 idled without it).
        _frac = float(os.environ.get("NAMI_COSINE_BUDGET_FRAC", "0"))
        if (_frac > 0 and time_budget and not _cosine_recomputed
                and epoch == warmup_epochs + 2):
            sec_per_epoch = (time.time() - start) / (epoch + 1)
            expected_epochs = max(20, int(time_budget * _frac / sec_per_epoch))
            _cosine_recomputed = True
            print(f"  📐 adaptive cosine (frac={_frac}): ~{sec_per_epoch:.0f}s/ep → "
                  f"expected_epochs={expected_epochs}")

        if epoch % 10 == 0 or epoch == epochs - 1:
            bpb = avg_loss / math.log(2) / avg_bpt
            elapsed = time.time() - start
            print(f"  ep {epoch:4d} | loss={avg_loss:.4f} | bpb={bpb:.4f} | "
                  f"lr={cur_lr:.5f} | {elapsed:.1f}s")

        if time_budget and (time.time() - start) >= time_budget:
            print(f"\n⏱️  Time budget reached ({time_budget}s)")
            break

    elapsed = time.time() - start
    steps = (epoch + 1) * n_batches_per_epoch
    print(f"⚡ {device}: {epoch + 1} epochs, {1000 * elapsed / max(steps, 1):.1f} ms/step "
          f"(~{steps} steps)")
    if device == "cl":
        # Probe, generate and save run on host arrays: same checkpoint format.
        model.to("cpu")
        numpy_grad.cl.disable()
    final_bpb = avg_loss / math.log(2) / avg_bpt
    print(f"\n⏱️  Total: {elapsed:.1f}s | loss={avg_loss:.4f} | bpb={final_bpb:.4f}")

    # Persona probe — Phase 0 gate
    print("\n🔮 Persona probe (Phase 0 gate):")
    persona_pass = 0
    for q, expected_prefix in PERSONA_PROBES:
        ids = tokenizer.encode(q)
        if not ids:
            print(f"  {q!r} → not in vocab, skipping")
            continue
        gen = model.generate(ids, max_new=20, temperature=0.01)
        completion = tokenizer.decode(gen[len(ids):])[:40]
        ok = expected_prefix in completion[:len(expected_prefix) + 4]
        mark = "✅" if ok else "❌"
        if ok:
            persona_pass += 1
        print(f"  {mark} {q!r} → {completion!r}  (expect prefix '{expected_prefix}')")
    print(f"\n📊 Persona: {persona_pass}/{len(PERSONA_PROBES)} pass")

    # Save weights so probe / chat modes can reuse them
    weights_path = HERE / "model_weights.json"
    model.save(str(weights_path), tokenizer=tokenizer)

    # Pin the tokenizer vocab next to weights so inference doesn't have to
    # rebuild from corpus (which drifts as topics/daily files change). The
    # 2026-05-10 voice-spike bug — model trained on vocab 3780, current
    # corpus produces 3738, token IDs misaligned, generate yields noise —
    # is caused by reconstructing the tokenizer at inference time. With a
    # frozen vocab.json next to model_weights.json, nami_voice.py and any
    # other inference path can decode against the exact ID space the model
    # was trained on.
    if isinstance(tokenizer, WordTokenizer):
        vocab_path = HERE / "tokenizer_vocab.json"
        save_vocab(tokenizer, vocab_path)
        print(f"💾 Tokenizer vocab saved to {vocab_path} ({tokenizer.vocab_size} tokens)")

    # Log to experiments.jsonl
    result = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "phase": 0,
        "epochs": epoch + 1,
        "elapsed_s": round(elapsed, 1),
        "final_loss": round(float(avg_loss), 6),
        "final_bpb": round(float(final_bpb), 6),
        "config": {
            "d_model": d_model, "d_ff": d_ff, "num_heads": num_heads,
            "num_layers": num_layers, "max_seq_len": max_seq_len,
            "lr": lr, "vocab_size": tokenizer.vocab_size,
            "params": model.param_count,
            "tokenizer": tokenizer.name,
            "corpus_chunks": len(corpus),
            "BATCH_SIZE": BATCH_SIZE,
            "dtype": np.dtype(DTYPE).name,
        },
    }
    with open(HERE / "experiments.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
    print("📝 Experiment logged")


def _load_for_inference():
    """Common path for probe / chat: load weights + tokenizer."""
    try:
        return load_checkpoint(HERE)   # LM-02: the vocab saved with the weights
    except (FileNotFoundError, ValueError) as e:
        print(f"❌ {e}")
        sys.exit(1)


def probe():
    """Run the 5 phase-0 persona probes against the saved checkpoint."""
    model, tok = _load_for_inference()
    print("\n🔮 Persona probe (saved checkpoint):")
    persona_pass = 0
    for q, expected_prefix in PERSONA_PROBES:
        ids = tok.encode(q)
        if not ids:
            print(f"  {q!r} → not in vocab, skipping"); continue
        gen = model.generate(ids, max_new=20, temperature=0.01)
        completion = tok.decode(gen[len(ids):])[:40]
        ok = expected_prefix in completion[:len(expected_prefix) + 4]
        mark = "✅" if ok else "❌"
        if ok:
            persona_pass += 1
        print(f"  {mark} {q!r} → {completion!r}  (expect '{expected_prefix}')")
    print(f"\n📊 Persona: {persona_pass}/{len(PERSONA_PROBES)} pass")


def chat():
    """Interactive REPL — talk to nami-lm using saved weights.
    Type the question, press Enter, see the model's completion.
    'q' / 'quit' / Ctrl-D to exit."""
    model, tok = _load_for_inference()
    print("\n🌊 nami-lm chat — type a question, q/quit to exit\n")
    while True:
        try:
            q = input("❓ ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in ("q", "quit", "exit"):
            break
        if not q:
            continue
        # Strip any trailing question marks; the corpus uses 「？」
        # between question and answer, so we re-add it consistently.
        q = q.rstrip("?？") + "？"
        ids = tok.encode(q)
        if not ids:
            print("   (couldn't encode that — chars not in vocab)\n")
            continue
        gen = model.generate(ids, max_new=40, temperature=0.05)
        answer = tok.decode(gen[len(ids):])
        print(f"🌊 {answer}\n")


if __name__ == "__main__":
    if "--probe" in sys.argv:
        probe()
    elif "--chat" in sys.argv:
        chat()
    elif "--auto" in sys.argv:
        train(epochs=9999, time_budget=TIME_BUDGET)
    else:
        train()
