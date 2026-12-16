#!/usr/bin/env python3
"""Free-writing probe: continue a few prefixes with a saved checkpoint.

    python tools_freewrite.py runs/<name> [runs/<name2> ...]

Prints one JSON line per checkpoint: {"dir": ..., "samples": {prefix: continuation}}.
generate() is greedy (argmax after the repetition penalty), so the output is
deterministic; it stops at the EOS marker or after 40 new tokens.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")

from train import GPTMini, WordTokenizer  # noqa: E402

PREFIXES = ("今天天氣", "因為下雨", "海裡有", "我喜歡", "小明去")


def samples(model_dir: Path) -> dict:
    tok = WordTokenizer.load(str(model_dir / "tokenizer_vocab.json"))
    model = GPTMini.load(str(model_dir / "model_weights.json"))
    eos = getattr(tok, "token2id", {}).get("∎")
    out = {}
    for p in PREFIXES:
        ids = tok.encode(p)
        gen = model.generate(ids, max_new=40, temperature=0.3, eos_id=eos)
        out[p] = tok.decode(gen[len(ids):]).split("∎")[0]
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps({"dir": d, "samples": samples(Path(d))}, ensure_ascii=False),
              flush=True)
