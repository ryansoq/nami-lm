"""grow.py: grow a small nami-lm checkpoint into a wider / deeper shape
without changing what it computes (function-preserving growth).

    python grow.py SRC_DIR OUT_DIR [--d-model 320 --d-ff 640 --layers 4]
                   [--like D:/nami-lm-5p5m/stage1] [--noise 0.02] [--seed 0]
                   [--residual copy|zero]

SRC_DIR holds model_weights.json + tokenizer_vocab.json (a 1.3 M d128/ff256/L4
checkpoint, say). OUT_DIR gets the grown model_weights.json (same vocab, same
fingerprint) and a copy of tokenizer_vocab.json, ready to be a stage-1 init
(`nightly.py --stage1 OUT_DIR`). Ideas: Net2Net (arXiv:1511.05641), Staged
Training (arXiv:2203.06211), MSG (arXiv:2305.02869), LLaMA Pro (2401.02415).

How the function is kept (model = train.GPTMini: pre-LN blocks with bias-free
LayerNorm, 8-head attention, SwiGLU; GELU head with no final LN; logits tied to
token_emb):

* Hidden units (SwiGLU inner, head d_ff, extra per-head q/v dims): the input
  side of a new unit is random small (N(0, noise)), its output side is zero.
* Attention heads: the head count stays, each head gets wider (hd -> HD). Old
  head h dims j sit at h*HD + j. Extra q dims are random, extra k dims zero, so
  q.k is unchanged; the 1/sqrt(head_dim) scale is undone by multiplying the old
  q columns by sqrt(HD/hd). Extra v dims are random, their Wo rows are zero.
* Residual stream d -> D, `--residual copy` (default, exact up to LN eps):
  everything that writes into the residual (token/pos embedding, Wo, ff_w2)
  writes x_new = M x_old, where M is [I; I; ...; mean rows]: c whole copies of
  the old d dims, then r = D - c*d dims that hold mean(x_old). Then
  mean(x_new) = mean(x_old) and the centred x_new = [y; y; ..; 0], so
  var(x_new) = (c*d/D) var(x_old). LayerNorm gammas are copied along M and
  scaled by sqrt(c*d/D), so LN_new(x_new) = [LN(x); LN(x); ..; 0] except that
  eps acts as eps*D/(c*d) (1.25e-5 instead of 1e-5 for 128 -> 320): relative
  error ~ 0.125 * eps / var, measured in tests/test_grow.py.
  Readers of the residual (Wq/Wk/Wv/w1/gate via LN, head_w1 directly) get
  random rows R on the new dims and old rows W - P^T R (P = the copy part of
  M), so the copies add up to the old reading exactly and the copies still
  differ from each other (no symmetry).
* `--residual zero`: the plain "new dims = 0" pad. LN then normalises over D
  with zeros in the new dims, which changes mean and variance: approximate only
  (kept for the comparison in the report).
* Depth: new blocks are appended with LN gamma 1, random Wq/Wk/Wv/w1/gate and
  zero Wo and ff_w2, so each starts as the identity (LLaMA Pro style).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def residual_map(d: int, D: int, mode: str = "copy") -> np.ndarray:
    """M (D x d) with x_new = M @ x_old. Rows 0..d-1 are the identity."""
    if D < d:
        raise ValueError(f"can only grow: d_model {d} -> {D}")
    M = np.zeros((D, d))
    if mode == "zero":
        M[:d] = np.eye(d)
        return M
    if mode != "copy":
        raise ValueError(f"unknown residual mode {mode!r}")
    c = D // d
    for k in range(c):
        M[k * d:(k + 1) * d] = np.eye(d)
    M[c * d:] = 1.0 / d                     # mean rows
    return M


def _ln_read_map(M: np.ndarray, d: int, mode: str) -> np.ndarray:
    """What an LN output looks like in the new space, before gamma: the copy
    rows of M (the mean rows give 0 after centring)."""
    if mode == "zero":
        return M
    P = M.copy()
    c = M.shape[0] // d
    P[c * d:] = 0.0
    return P


def _reader(W_old, P, D, n_out_new, col_map, rng, noise, zero_cols=()):
    """New reader weights (D x n_out_new) whose mapped columns compute the old
    reading of x_old when fed P @ (something of x_old); other columns random,
    zero_cols zero."""
    d = W_old.shape[0]
    W = rng.normal(0.0, noise, (D, n_out_new))
    Pext = P[d:]                            # (D-d) x d
    for j_old, j_new in enumerate(col_map):
        W[:d, j_new] = W_old[:, j_old] - Pext.T @ W[d:, j_new]
    for j in zero_cols:
        W[:, j] = 0.0
    return W


def _writer(W_old, M, n_in_new, row_map):
    """New writer weights (n_in_new x D): old rows at row_map, written along
    M (x_new = M x_old); new rows zero."""
    W = np.zeros((n_in_new, M.shape[0]))
    for i_old, i_new in enumerate(row_map):
        W[i_new] = M @ W_old[i_old]
    return W


def grow_state(state: dict, d_model: int, d_ff: int, num_layers: int,
               noise: float = 0.02, seed: int = 0, residual: str = "copy") -> dict:
    """Return a grown copy of a GPTMini state dict (as written by GPTMini.save)."""
    rng = np.random.default_rng(seed)
    cfg = state["config"]
    d, ff, H, L = cfg["d_model"], cfg["d_ff"], cfg["num_heads"], cfg["num_layers"]
    D, FF, LL = d_model, d_ff, num_layers
    if D % H:
        raise ValueError(f"d_model {D} not divisible by {H} heads")
    if FF < ff or LL < L:
        raise ValueError(f"can only grow: d_ff {ff} -> {FF}, layers {L} -> {LL}")
    if state.get("out_proj") is not None:
        raise ValueError("untied out_proj checkpoints are not supported")
    hd, HD = d // H, D // H
    fi, FI = max(ff * 2 // 3, 1), max(FF * 2 // 3, 1)      # SwiGLU inner dims
    M = residual_map(d, D, residual)
    P = _ln_read_map(M, d, residual)
    c = D // d if residual == "copy" else 1
    g_scale = np.sqrt(c * d / D) if residual == "copy" else 1.0
    A = np.asarray

    head_map = [h * HD + j for h in range(H) for j in range(hd)]   # old attn dim -> new
    extra_attn = sorted(set(range(D)) - set(head_map))
    q_scale = np.sqrt(HD / hd)

    def ln_gamma(g):
        return (M @ A(g)) * g_scale if residual == "copy" else np.concatenate([A(g), np.ones(D - d)])

    def ln_reader(W_old, n_out, col_map, zero_cols=()):
        # LN_new output = g_new * (M y) / s_new with g_new = sqrt(c d/D) M g_old,
        # i.e. P (g_old y) / sqrt(var + eps'): the reader sees P (old LN output).
        return _reader(A(W_old), P, D, n_out, col_map, rng, noise, zero_cols)

    out: dict = {"config": dict(cfg, d_model=D, d_ff=FF, num_layers=LL)}
    out["token_emb"] = (A(state["token_emb"]) @ M.T).tolist()
    out["pos_emb"] = (A(state["pos_emb"]) @ M.T).tolist()
    out["out_proj"] = None
    # head: Linear(d, ff) GELU Linear(ff, d), reads the raw residual.
    out["head_w1"] = _reader(A(state["head_w1"]), M, D, FF, list(range(ff)), rng, noise).tolist()
    hw2 = np.zeros((FF, D))
    hw2[:ff, :d] = A(state["head_w2"])       # h_new = [h_old, 0]: logits = h_old . emb_old
    out["head_w2"] = hw2.tolist()

    blocks = []
    for b in state["blocks"]:
        if b.get("ln1_b") is not None or b.get("ln2_b") is not None or b.get("Wq_b") is not None:
            raise ValueError("biased LN / attention checkpoints are not supported")
        Wq = A(b["Wq"]) * q_scale
        nb = {"ln1_g": ln_gamma(b["ln1_g"]).tolist(), "ln1_b": None,
              "ln2_g": ln_gamma(b["ln2_g"]).tolist(), "ln2_b": None,
              "Wq_b": None, "Wk_b": None, "Wv_b": None, "Wo_b": None}
        nb["Wq"] = ln_reader(Wq, D, head_map).tolist()
        nb["Wk"] = ln_reader(b["Wk"], D, head_map, zero_cols=extra_attn).tolist()
        nb["Wv"] = ln_reader(b["Wv"], D, head_map).tolist()
        nb["Wo"] = _writer(A(b["Wo"]), M, D, head_map).tolist()
        nb["ff_w1"] = ln_reader(b["ff_w1"], FI, list(range(fi))).tolist()
        nb["ff_gate"] = ln_reader(b["ff_gate"], FI, list(range(fi))).tolist()
        nb["ff_w2"] = _writer(A(b["ff_w2"]), M, FI, list(range(fi))).tolist()
        blocks.append(nb)
    for _ in range(LL - L):                  # identity blocks
        blocks.append({
            "ln1_g": np.ones(D).tolist(), "ln1_b": None, "ln2_g": np.ones(D).tolist(), "ln2_b": None,
            "Wq": rng.normal(0, noise, (D, D)).tolist(), "Wk": rng.normal(0, noise, (D, D)).tolist(),
            "Wv": rng.normal(0, noise, (D, D)).tolist(), "Wo": np.zeros((D, D)).tolist(),
            "Wq_b": None, "Wk_b": None, "Wv_b": None, "Wo_b": None,
            "ff_w1": rng.normal(0, noise, (D, FI)).tolist(),
            "ff_gate": rng.normal(0, noise, (D, FI)).tolist(),
            "ff_w2": np.zeros((FI, D)).tolist()})
    out["blocks"] = blocks
    if state.get("tokenizer"):
        out["tokenizer"] = state["tokenizer"]
    return out


def grow_dir(src, out, d_model, d_ff, num_layers, noise=0.02, seed=0, residual="copy"):
    src, out = Path(src), Path(out)
    if out.resolve() == src.resolve():
        raise ValueError("OUT_DIR must differ from SRC_DIR")
    state = json.loads((src / "model_weights.json").read_text(encoding="utf-8"))
    new = grow_state(state, d_model, d_ff, num_layers, noise, seed, residual)
    out.mkdir(parents=True, exist_ok=True)
    vocab = src / "tokenizer_vocab.json"
    if vocab.exists():
        shutil.copy2(vocab, out / "tokenizer_vocab.json")
        if not new.get("tokenizer"):             # legacy weights: pin the vocab now
            import train
            tok = train.WordTokenizer.load(str(vocab))
            new["tokenizer"] = {"name": "WordTokenizer", "vocab_size": tok.vocab_size,
                                "fingerprint": train.vocab_fingerprint(tok)}
    (out / "model_weights.json").write_text(json.dumps(new), encoding="utf-8")
    meta = {"grown_from": str(src), "from_config": state["config"], "config": new["config"],
            "noise": noise, "seed": seed, "residual": residual}
    (out / "grow_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return new


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--like", help="checkpoint dir whose config gives d_model / d_ff / layers")
    ap.add_argument("--d-model", type=int, default=320)
    ap.add_argument("--d-ff", type=int, default=640)
    ap.add_argument("--layers", type=int, default=None, help="default: same as SRC")
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--residual", choices=("copy", "zero"), default="copy")
    a = ap.parse_args(argv)
    src_cfg = json.loads((Path(a.src) / "model_weights.json").read_text(encoding="utf-8"))["config"]
    D, FF, LL = a.d_model, a.d_ff, a.layers or src_cfg["num_layers"]
    if a.like:
        cfg = json.loads((Path(a.like) / "model_weights.json").read_text(encoding="utf-8"))["config"]
        if cfg["num_heads"] != src_cfg["num_heads"] or cfg["vocab_size"] != src_cfg["vocab_size"]:
            raise SystemExit(f"--like config {cfg} has other heads / vocab than {src_cfg}")
        D, FF, LL = cfg["d_model"], cfg["d_ff"], cfg["num_layers"]
    new = grow_dir(a.src, a.out, D, FF, LL, a.noise, a.seed, a.residual)
    print(f"grown {src_cfg} -> {new['config']} ({a.residual}) in {a.out}")


if __name__ == "__main__":
    main()
