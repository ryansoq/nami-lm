"""Which files in <clawd>/memory/nami-lm-corpus/ are read (2026-12-16).

Most curated files are always on. An opt-in file is skipped unless its env
switch is "1", so a new batch of teacher data can be A/B tested without
changing the nightly corpus:

    NAMI_TEACHER=1  teacher-qa-2026-12-16.jsonl (399 child-level q/reason/a
                    items: everyday life, why, ocean, cause and effect,
                    honest "I can't see / don't know")

exam.py never reads opt-in files, so exam v1 keeps its pinned item set.
"""
import json
import os
from pathlib import Path

OPT_IN = {
    "teacher-qa-2026-12-16.jsonl": "NAMI_TEACHER",
}


def opt_in_enabled(name: str, env=None) -> bool:
    """True for an always-on file, or an opt-in file whose switch is "1"."""
    env = os.environ if env is None else env
    var = OPT_IN.get(name)
    return var is None or env.get(var, "0").strip() == "1"


def curated_files(corpus_dir: Path, pattern: str = "*.jsonl", env=None,
                  opt_in: bool = True) -> list[Path]:
    """Sorted files matching pattern. opt_in=False drops every opt-in file
    whatever the env says (exam.py); otherwise their switches decide."""
    out = []
    for p in sorted(Path(corpus_dir).glob(pattern)):
        if p.name in OPT_IN and not (opt_in and opt_in_enabled(p.name, env)):
            continue
        out.append(p)
    return out


def read_qa(path: Path) -> tuple[list[tuple[str, str]], int]:
    """(q, a) pairs of a curated jsonl file and the number of bad rows.
    Extra fields (reason, why, src, cat) are dropped: the corpus is
    question -> answer only."""
    pairs, bad = [], 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            q, a = row["q"].strip(), row["a"].strip()
        except (ValueError, KeyError, TypeError, AttributeError):
            bad += 1
            continue
        if not q or not a:
            bad += 1
            continue
        pairs.append((q, a))
    return pairs, bad
