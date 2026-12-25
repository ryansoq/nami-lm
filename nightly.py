#!/usr/bin/env python3
"""
One unattended nami-lm experiment: rebuild corpus → train (time-budgeted) →
eval → keep the checkpoint only if it beats the best so far.

    python nightly.py                      # 5.5 M, compiler GPU trainer, QA 30 ep / cosine 15
    python nightly.py --size 1p3m          # the 1.3 M recipe (QA 65 / cosine 30) until 12-23
    python nightly.py --trainer numpy      # train.py, 20-min budget
    python nightly.py --budget-min 5       # smoke test
    python nightly.py --label hyp93-xyz    # tag the run in runs/history.jsonl

Writes (all gitignored):
    logs/nightly-<ts>.log      full synth + train + eval output
    runs/history.jsonl         one JSON row per run
    runs/best/                 best checkpoint: model_weights.json,
                               tokenizer_vocab.json, phase0_qa.jsonl, result.json
Prints one summary line at the end, e.g.
    NIGHTLY 2026-12-17 03:00 KEEP stable 45/47 (best 45/47) strict 48/51 exam 104/122 (best 108/122) v2 101/420 (best 84/420) [v2] fluency 57.1 (best 48.2) bpb 0.0480 ep 290 92m [nightly]

Two-stage (2026-12-17): with $NAMI_STAGE1 (nightly.cmd sets runs\\stage1) or
--stage1 DIR, training starts from that kids stage-1 checkpoint with its frozen
vocab, lr 0.001 and the --size preset's cosine; see stage1_env().

Model size (2026-12-23, item 38): --size 5p5m (default, $NAMI_SIZE) trains the
5.5 M model (d320/ff640/L4) from D:/nami-lm-5p5m/stage1 with the patched
compiler checkout D:/nami-lm-5p5m/ngc for QA 30 epochs / cosine 15; --size
1p3m is the earlier 1.3 M recipe (runs/stage1, D:/ngc-train, 65 / 30). The
model dims always come from the stage-1 checkpoint; see SIZES / apply_size().

Decision rule (2026-12-16, replaces the stable-first / exam-v1 rules): see
decide(). Both checkpoints (new and runs/best) take exam v1 (exam.py) and exam
v2 (exam.py --v2) in the same run. KEEP needs no veto (v1 within 11 of the best
and of the highest v1 ever kept, held-out within 2, v2 within 15, stable /
strict at most 1 below runs/floor.json) and a win: v1 above the best, or v2 at
least 15 above it. Fluency (fluency.py: free writing, 0-100) is measured for
both checkpoints; since 2026-12-25 (item 42) it vetoes a run below
min(best fluency, 72) - 3 (--fluency-cap / --fluency-margin, off with
--no-fluency-veto or $NAMI_FLUENCY_VETO=0). The repo-root model_weights.json is always left holding runs/best/ so
web_chat / chat.py / eval.py keep serving the best model.

Honors the STOP file (program.md §5.4): exits 0 with "PAUSED" while it exists,
unless --ignore-stop. Corpus source is $NAMI_CLAWD, else ~/clawd, else D:/Nami.
Exit code: 0 ran (KEEP or REVERT) or paused, 1 failure.

Silent deaths (2026-12-14): a run whose whole process tree is killed from
outside (machine crash, a tool killing its process tree) cannot log anything.
So the summary gets a START line before training, runs/current.json records the
run while it is in flight, and the next nightly prints a DIED line for a run
that never finished. train.py runs with faulthandler so a native crash still
leaves a stack in the log.

GPU trainer (2026-12-19): --trainer compiler (default) trains with the
numpy-grad-compiler GPU step from the pinned checkout --ngc (per --size) for
--epochs (per --size); on any failure to start or error it falls back to train.py. Both
hold D:/gpu-train.lock, share a --gpu-max-min 20 cap and stop at 95 C; see
train(). The summary line says which trainer ran ("trainer compiler 98s").

Cool-down (2026-12-18): the 12/18 04:34 crash came in eval.py right after 90
min of GPU training, and eval alone measured safe (86 C) by day. So the
machine idles --cooldown-min minutes (default 5, $NAMI_COOLDOWN_MIN; 0 = off)
between train.py and eval.py; the log records temps.csv before and after.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
LOGS, RUNS = HERE / "logs", HERE / "runs"
BEST = RUNS / "best"
FLOOR = RUNS / "floor.json"  # highest kept stable/strict, the exam rule's floor
ARTIFACTS = ("model_weights.json", "tokenizer_vocab.json")
CORPUS = HERE / "data" / "phase0_qa.jsonl"
CURRENT = RUNS / "current.json"   # present only while a run is in flight
COOLDOWN_MIN = 5.0                 # idle minutes between train.py and eval.py
TEMPS = Path(os.environ.get("NAMI_TEMPS", "D:/Nami/logs/temps.csv"))


def cooldown_default() -> float:
    """$NAMI_COOLDOWN_MIN, else COOLDOWN_MIN; a bad value falls back to it."""
    try:
        v = float(os.environ.get("NAMI_COOLDOWN_MIN", COOLDOWN_MIN))
    except ValueError:
        return COOLDOWN_MIN
    return v if v >= 0 else COOLDOWN_MIN


def last_temps(path: Path | None = None) -> str:
    """Last row of temps.csv, or '' when there is none (never raises)."""
    path = TEMPS if path is None else path
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4096))
            lines = f.read().decode("utf-8", "replace").strip().splitlines()
        return lines[-1].strip() if lines else ""
    except OSError:
        return ""


def cooldown(minutes: float, log, sleep=time.sleep, temps=last_temps) -> float:
    """Idle `minutes` between train.py and eval.py so the heat from training
    can drain before the eval chain loads the CPU. Returns seconds slept."""
    secs = max(0.0, float(minutes)) * 60
    if secs <= 0:
        log.write("\n$ cool-down: off\n")
        log.flush()
        return 0.0
    log.write(f"\n$ cool-down {minutes:g} min before eval (temps {temps() or 'n/a'})\n")
    log.flush()
    sleep(secs)
    log.write(f"$ cool-down done (temps {temps() or 'n/a'})\n")
    log.flush()
    return secs


# GPU trainer (2026-12-19, Ryan OK). The nightly trains with the
# numpy-grad-compiler GPU step (numpy_grad_compiler.nami_train, a drop-in for
# train.py --auto) from a pinned checkout ($NAMI_NGC, else per --size; 1.3 M: D:/ngc-train at
# compiler main 6157dd2, with numpy-grad 03debed in .deps/). Same corpus, init,
# np.random order and lr schedule as train.py; the v1b A/B (same 22,204 steps)
# took 90.7 s vs 1020.5 s with equal scores. It trains a fixed epoch count
# (--epochs, default 65 = what the 20-min numpy-grad nightly reached on
# 2026-12-19), not 11x more. Every training attempt holds D:/gpu-train.lock,
# stays inside --gpu-max-min (20) of GPU time, and is stopped at 95 C (last
# row of temps.csv). If the compiler path cannot start or fails, train.py
# (numpy-grad) runs instead in the GPU time left; a thermal stop ends the
# night with a FAIL line instead (no second GPU run on a hot machine).
TRAINERS = ("compiler", "numpy")
NGC_DIR = Path("D:/ngc-train")   # the 1.3 M recipe's checkout; $NAMI_NGC overrides (parser)
GPU_LOCK = Path(os.environ.get("NAMI_GPU_LOCK", "D:/gpu-train.lock"))
GPU_MAX_MIN = 20.0       # GPU minutes per nightly, lock to lock
TEMP_LIMIT = 95.0        # C, CPU or GPU
COMPILER_EPOCHS = 65
TEMP_COLS = ("cpu_pkg_c", "cpu_core_max_c", "gpu_core_c", "gpu_hot_c")


def env_default(name: str, default, cast: Callable[[Any], Any] = str):
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return cast(v)
    except ValueError:
        return default


def hot(limit: float = TEMP_LIMIT, path: Path | None = None) -> str | None:
    """'gpu_hot_c=95.0' if the last temps.csv row has a CPU/GPU column at or
    above limit, else None (also when there is no readable file)."""
    path = TEMPS if path is None else path
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            header = f.readline().strip().split(",")
    except OSError:
        return None
    row = dict(zip(header, last_temps(path).split(",")))
    for c in TEMP_COLS:
        try:
            v = float(row.get(c, "nan"))
        except ValueError:
            continue
        if v >= limit:
            return f"{c}={v:g}"
    return None


class GpuLock:
    """Hold D:/gpu-train.lock (name, start, pid) while training. Waits while
    someone else holds it (up to wait_min, then TimeoutError); deletes it on
    exit, also on failure, but only if it is still ours."""

    def __init__(self, path: Path, name: str, wait_min: float = 60.0, poll: float = 20.0,
                 log=None, sleep=time.sleep):
        self.path, self.name, self.wait_min, self.poll = Path(path), name, wait_min, poll
        self.log, self.sleep, self.mine, self.waited = log, sleep, None, 0.0

    def _say(self, msg):
        if self.log is not None:
            self.log.write(f"$ gpu lock: {msg}\n")
            self.log.flush()

    def __enter__(self):
        t0 = time.time()
        while True:
            mine = (f"{self.name}\nstart {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"pid {os.getpid()}\n")
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                self.waited = time.time() - t0
                try:
                    who = self.path.read_text(errors="replace").splitlines()[:1]
                except OSError:
                    who = ["?"]
                if self.waited >= self.wait_min * 60:
                    raise TimeoutError(f"{self.path} still held by {who} after "
                                       f"{self.wait_min:g} min")
                self._say(f"waiting, held by {who}")
                self.sleep(min(self.poll, self.wait_min * 60 - self.waited))
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(mine)
            self.mine = mine
            self._say(f"taken {time.strftime('%H:%M:%S')} after {self.waited:.0f} s wait")
            return self

    def __exit__(self, *exc):
        try:
            if self.mine and self.path.read_text(encoding="utf-8", errors="replace") == self.mine:
                self.path.unlink()
                self._say(f"released {time.strftime('%H:%M:%S')}")
        except OSError as e:
            self._say(f"could not remove {self.path}: {e}")
        return False


def run_guarded(cmd, log, env, deadline_s: float, hot_fn=hot, poll: float = 2.0,
                sleep=time.sleep) -> tuple[int, str | None]:
    """Run cmd (output to log) and stop it at the deadline or at TEMP_LIMIT.
    Returns (returncode, None | 'deadline ...' | 'thermal ...'). Only the
    child we started is terminated."""
    log.write(f"\n$ {' '.join(map(str, cmd))}\n")
    log.flush()
    t0 = time.time()
    try:
        p = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
    except OSError as e:
        log.write(f"$ could not start: {e}\n")
        return 127, None
    why = None
    try:
        while p.poll() is None:
            sleep(poll)
            if time.time() - t0 > deadline_s:
                why = f"deadline {deadline_s / 60:.1f} min"
            else:
                h = hot_fn()
                if h:
                    why = f"thermal {h} >= {TEMP_LIMIT:g} C"
            if why:
                p.terminate()
                break
    finally:
        if p.poll() is None and why is None:  # interrupted: never leave it behind
            p.terminate()
        p.wait()
    if why:
        log.write(f"\n$ stopped: {why}\n")
        log.flush()
    return p.returncode, why


def compiler_cmd(py: str, ngc: Path, epochs: int) -> list:
    return [py, "-u", "-m", "numpy_grad_compiler.nami_train", "--epochs", str(epochs),
            "--repo", str(HERE)]


def compiler_env(env: dict, ngc: Path) -> dict:
    """train.py's env plus the pinned compiler checkout and its numpy-grad."""
    out = dict(env, PYTHONPATH=str(ngc))
    deps = ngc / ".deps" / "numpy-grad"
    if deps.is_dir():
        out["NUMPY_GRAD_PATH"] = str(deps)
    return out


def compiler_problem(ngc: Path, cfg: dict | None = None) -> str | None:
    """Why the compiler trainer cannot even start, or None. With a model cfg
    that is not nami_train's built-in d_ff 256 / 4 layers, the checkout must
    read NAMI_D_FF / NAMI_LAYERS (stock nami_train hard-codes them and would
    stop on the stage-1 shape mismatch)."""
    src = ngc / "numpy_grad_compiler" / "nami_train.py"
    if not src.is_file():
        return f"no {src}"
    if cfg and (cfg.get("d_ff", 256) != 256 or cfg.get("num_layers", 4) != 4):
        text = src.read_text(encoding="utf-8", errors="replace")
        missing = [v for v in ("NAMI_D_FF", "NAMI_LAYERS") if v not in text]
        if missing:
            return (f"{src} does not read {'/'.join(missing)} "
                    f"(model d_ff {cfg.get('d_ff')} layers {cfg.get('num_layers')})")
    return None


# Model size (2026-12-23, item 38, Ryan OK): the nightly trains the 5.5 M "big
# brain" (d320 / ff640 / 8 heads / 4 layers) from its own kids stage-1 for QA
# 30 epochs / cosine 15. The 12-23 A/B on the merged corpus (paraphrase data,
# a9be0d4), seeds 42-44: v1 114.3, v2 177.0, fluency 68.2 vs the 1.3 M QA65
# recipe's 110.0 / 150.3 / 71.1 (see the reviews nami-lm-paraphrase-2026-12-23
# and nami-lm-qa30-latest-2026-12-23). The 5.5 M recipe needs a compiler
# checkout that reads NAMI_D_FF / NAMI_LAYERS, so it has its own pinned copy.
# Both inputs live in D:/nami-lm-5p5m (README.txt there). The keep rule and
# runs/best are the same for every size. Back to the 1.3 M recipe:
# --size 1p3m, or NAMI_SIZE=1p3m. An explicit --stage1 / --ngc / --epochs /
# --cosine-epochs (or NAMI_STAGE1 / NAMI_NGC / NAMI_TRAIN_EPOCHS) still wins
# over the preset. The model dims always come from the stage-1 checkpoint.
SIZES = {
    "5p5m": {"stage1": "D:/nami-lm-5p5m/stage1", "ngc": "D:/nami-lm-5p5m/ngc",
             "epochs": 30, "cosine": 15},
    "1p3m": {"stage1": "runs/stage1", "ngc": str(NGC_DIR),
             "epochs": COMPILER_EPOCHS, "cosine": 30},
}
DEFAULT_SIZE = "5p5m"
CFG_ENV = (("d_model", "NAMI_D_MODEL"), ("d_ff", "NAMI_D_FF"), ("num_heads", "NAMI_HEADS"),
           ("num_layers", "NAMI_LAYERS"), ("max_seq_len", "NAMI_MAX_SEQ_LEN"))


def apply_size(a) -> None:
    """Fill a.stage1 / a.ngc / a.epochs / a.cosine_epochs left unset (None)
    from the a.size preset."""
    p = SIZES[a.size]
    if a.stage1 is None:
        a.stage1 = p["stage1"]
    if a.ngc is None:
        a.ngc = Path(p["ngc"])
    if a.epochs is None:
        a.epochs = p["epochs"]
    if a.cosine_epochs is None and str(a.stage1).lower() != "none":
        a.cosine_epochs = p["cosine"]


def checkpoint_config(weights: Path) -> dict | None:
    """The "config" dict at the head of a model_weights.json (train.py writes
    it first), read without parsing the whole file. None if not found."""
    try:
        with open(weights, "rb") as f:
            head = f.read(4096).decode("utf-8", "replace")
    except OSError:
        return None
    m = re.search(r'"config"\s*:\s*(\{[^{}]*\})', head)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except ValueError:
        return None


def model_env(cfg: dict) -> dict:
    """NAMI_D_MODEL / D_FF / HEADS / LAYERS / MAX_SEQ_LEN for a model config, so
    train.py and nami_train build the stage-1 checkpoint's shape."""
    return {var: str(cfg[k]) for k, var in CFG_ENV if k in cfg}


def stage1_model_env(stage1: Path, env: dict) -> tuple[dict, dict]:
    """(env, cfg): env with the stage-1 checkpoint's model dims, so the run
    builds its shape (5.5 M or 1.3 M) whatever NAMI_D_* the caller had set.
    Raises ValueError when the checkpoint has no readable config."""
    cfg = checkpoint_config(Path(stage1) / "model_weights.json")
    if not cfg:
        raise ValueError(f'no "config" at the head of {Path(stage1) / "model_weights.json"}')
    return dict(env, **model_env(cfg)), cfg


def model_tag(cfg: dict | None) -> str:
    if not cfg:
        return "?"
    return f"d{cfg.get('d_model')}/ff{cfg.get('d_ff')}/L{cfg.get('num_layers')}"


def train(a, log, env, log_path, result, run_cmd=run_guarded) -> str | None:
    """Train once with a.trainer (falling back to numpy-grad), holding the GPU
    lock. Sets result['trainer'] etc. Returns None on success, else the FAIL
    message for the summary line."""
    py = sys.executable
    init_w = a.stage1_dir / "model_weights.json" if a.stage1_dir is not None else None
    gpu_s = a.gpu_max_min * 60

    def segment_ok(marker):
        if init_w is None:
            return True
        text = log_path.read_text(encoding="utf-8", errors="replace")
        return init_was_loaded(text[text.rfind(marker):], init_w)

    def mark(name):
        m = f"\n$ ===== trainer {name} ({time.strftime('%H:%M:%S')}) =====\n"
        log.write(m)
        log.flush()
        return m.strip()

    try:
        lock = GpuLock(GPU_LOCK, f"nami-lm nightly [{a.label}] pid {os.getpid()}",
                       wait_min=a.lock_wait_min, log=log)
        lock.__enter__()
    except (TimeoutError, OSError) as e:
        result["trainer"] = "none"
        return f"GPU lock: {e}"
    try:
        t_start = time.time()
        reason = None
        if a.trainer == "compiler":
            reason = compiler_problem(a.ngc, getattr(a, "model_cfg", None))
            if reason is None:
                m = mark("compiler")
                rc, why = run_cmd(compiler_cmd(py, a.ngc, a.epochs), log,
                                  compiler_env(env, a.ngc), gpu_s)
                if why and why.startswith("thermal"):
                    result["trainer"] = "compiler (stopped)"
                    return f"{why} during compiler training — GPU run stopped, no fallback"
                if rc == 0 and not why and segment_ok(m):
                    result["trainer"] = "compiler"
                    result["train_s"] = round(time.time() - t_start)
                    result["train_epochs_target"] = a.epochs
                    return None
                reason = why or (f"rc={rc}" if rc else "stage-1 init not loaded")
            log.write(f"\n$ compiler trainer failed ({reason}); falling back to train.py\n")
            log.flush()
            result["fallback"] = f"compiler {reason}"[:160]
        left_min = (gpu_s - (time.time() - t_start)) / 60
        budget = min(a.budget_min, left_min - 2)  # 2 min for start-up, probe, save
        if budget < 1:
            result["trainer"] = "none"
            return f"no GPU time left for the numpy fallback ({left_min:.1f} min)"
        m = mark("numpy")
        rc, why = run_cmd([py, "-u", "train.py", "--auto"], log,
                          dict(env, NAMI_TIME_BUDGET_MIN=f"{budget:g}"), left_min * 60)
        result["trainer"] = "numpy" + (" (fallback)" if reason else "")
        result["train_s"] = round(time.time() - t_start)
        if why:
            return f"train.py stopped: {why}"
        if rc != 0:
            return f"train.py rc={rc}"
        if not segment_ok(m):
            return "stage-1 weights not loaded (no '🔁 init from' line)"
        return None
    finally:
        lock.__exit__(None, None, None)


def report_unfinished() -> None:
    """A run that left runs/current.json behind died without a summary line."""
    try:
        cur = json.loads(CURRENT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    log = HERE / cur.get("log", "")
    last, mtime = "", "?"
    try:
        lines = [l for l in log.read_text(encoding="utf-8").splitlines() if l.strip()]
        last = lines[-1].strip()[:120] if lines else ""
        mtime = time.strftime("%H:%M", time.localtime(log.stat().st_mtime))
    except OSError:
        pass
    print(f"NIGHTLY {cur.get('ts', '?')} DIED [{cur.get('label', '?')}] "
          f"pid {cur.get('pid')} log {cur.get('log')} last write {mtime}: {last}",
          flush=True)
    CURRENT.unlink(missing_ok=True)


def clawd_root() -> str | None:
    for c in (os.environ.get("NAMI_CLAWD"), str(Path.home() / "clawd"), "D:/Nami"):
        if c and Path(c).is_dir():
            return c
    return None


def sh(cmd, log, env, timeout=None) -> int:
    log.write(f"\n$ {' '.join(map(str, cmd))}\n")
    log.flush()
    return subprocess.run(cmd, cwd=HERE, env=env, stdout=log,
                          stderr=subprocess.STDOUT, timeout=timeout).returncode


# Two-stage nightly (2026-12-17, E7). Every night starts from the same kids
# stage-1 checkpoint (runs/stage1/: E7's e7a-stage1-s42, pretrained on the
# fzmnm kid dialogues) and fine-tunes it on the freshly synthesised QA corpus.
# E7: +20 exam v2 and +10 fluency over training from scratch, 3 seeds each.
# The kids data itself is never in the QA corpus: the checkpoint carries it.
# The vocab is frozen to the checkpoint's (= runs/best's), so corpus rows with
# a token outside it are dropped (WordTokenizer.encode would silently skip the
# token and train on a corrupted row). NAMI_STAGE1 (set by nightly.cmd) or
# --stage1 turns it on; --stage1 none turns it off.
STAGE1_LR = "0.001"    # E7 stage 2
STAGE1_COSINE = 30     # E7 stage 2 (10 min = ~32 epochs); the rest at the lr floor


def stage1_env(stage1: Path, env: dict) -> dict:
    """env for fine-tuning from a stage-1 dir; raises if the checkpoint is missing."""
    w, v = Path(stage1) / "model_weights.json", Path(stage1) / "tokenizer_vocab.json"
    for f in (w, v):
        if not f.exists():
            raise FileNotFoundError(f"stage-1 checkpoint incomplete: {f} missing")
    out = {k: val for k, val in env.items() if k != "NAMI_CORPUS"}
    out["NAMI_INIT"], out["NAMI_VOCAB"] = str(w), str(v)
    out.setdefault("NAMI_LR", STAGE1_LR)
    return out


def init_was_loaded(log_text: str, weights: Path) -> bool:
    """train.py prints '🔁 init from <path>' only after loading NAMI_INIT."""
    return f"🔁 init from {weights}" in log_text


def cosine_for(requested, stage1: bool) -> int:
    if requested is not None:
        return requested
    return STAGE1_COSINE if stage1 else 60


def filter_to_vocab(corpus: Path, vocab: list) -> tuple[int, int, list]:
    """Drop corpus rows with a token outside vocab, in place.
    Returns (kept, dropped, up to 5 dropped row texts)."""
    from train import EOS, WordTokenizer
    tok, known = WordTokenizer(vocab=["x"]), set(vocab)
    kept_lines, dropped, examples = [], 0, []
    for line in Path(corpus).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        text = (f"{d['text'].strip()}{EOS}" if "text" in d else
                f"{d['q'].strip().rstrip('?？')}？{d['a'].strip()}{EOS}")
        if all(t in known for t in tok._tokenize(text)):
            kept_lines.append(line)
        else:
            dropped += 1
            if len(examples) < 5:
                examples.append(text)
    Path(corpus).write_text("".join(l + "\n" for l in kept_lines), encoding="utf-8")
    return len(kept_lines), dropped, examples


# Keep rule (2026-12-16). Exam v1 alone promoted lucky seeds: its seed sd is
# ~5.6 items, and three runs in a row were kept on +1..+4. A run is KEEP only if
#   no veto:  v1   >= max(best v1, kept-v1 floor) - V1_SLACK
#             held-out >= best held-out - HOLDOUT_SLACK
#             v2   >= best v2 - V2_SLACK                (when both have v2)
#             stable / strict >= floor - 1             (runs/floor.json, as before)
#   and a win: v1 > best v1, or v2 >= best v2 + V2_GAIN.
# The slacks are ~2 seed sd (E1: v1 sd 5.6, held-out sd 0.6-2, v2 sd 7.5), so
# a seed's noise neither vetoes nor wins on its own; a v2 win must be 2 sd.
# The v1 veto is measured from the highest v1 ever kept (floor.json "exam_v1"),
# not only the current best, so successive v2 KEEPs cannot walk v1 down 11 at a
# time. Without v1 scores for both checkpoints nothing is kept (except the very
# first run). stable/strict/bpb (key()) are no longer a way to win.
V1_SLACK, HOLDOUT_SLACK, V2_SLACK, V2_GAIN = 11, 2, 15, 15

# Fluency veto (2026-12-25, item 42): the 12/25 KEEP promoted fluency 59.9 over
# a best of 76.9 because no rule looked at fluency. A run is vetoed when
#   fluency < min(best fluency, FLUENCY_CAP) - FLUENCY_MARGIN
# The cap keeps one very fluent best from vetoing every run after it; the
# margin is noise slack. Best fluency is this run's measurement of runs/best
# (fluency_best), else what runs/best/result.json recorded; with no best (or
# no new) fluency the veto is skipped. fluency_margin=None turns it off.
FLUENCY_MARGIN, FLUENCY_CAP = 3.0, 72.0


def fluency_veto(result: dict, prev: dict | None, margin: float | None = FLUENCY_MARGIN,
                 cap: float = FLUENCY_CAP) -> str | None:
    """'fluency X < Y' when the fluency veto fires, else None."""
    if margin is None:
        return None
    new = result.get("fluency_new")
    best = result.get("fluency_best")
    if best is None:
        best = (prev or {}).get("fluency_new")
    if not isinstance(new, (int, float)) or not isinstance(best, (int, float)):
        return None
    limit = round(min(best, cap) - margin, 1)
    if new < limit:
        return f"fluency {new:g} < {limit:g}"
    return None


def decide(result: dict, prev: dict | None, floor: dict,
           fluency_margin: float | None = FLUENCY_MARGIN,
           fluency_cap: float = FLUENCY_CAP) -> bool:
    """KEEP or not; sets result["floor"] and result["keep_rule"]."""
    f_stable = max(floor.get("stable_total", -1), (prev or {}).get("stable_total", -1))
    f_strict = max(floor.get("strict_total", -1), (prev or {}).get("strict_total", -1))
    result["floor"] = [f_stable, f_strict]
    if prev is None:
        result["keep_rule"] = "first run"
        return True
    en, eb = result.get("exam_new"), result.get("exam_best")
    hn, hb = result.get("exam_new_holdout"), result.get("exam_best_holdout")
    v2n, v2b = result.get("exam2_new"), result.get("exam2_best")
    if not (en and eb):
        result["keep_rule"] = "no exam v1 score"
        return False
    v1_ref = max(eb[0], floor.get("exam_v1", -1))
    vetoes = []
    if en[0] < v1_ref - V1_SLACK:
        vetoes.append(f"v1 {en[0]} < {v1_ref}-{V1_SLACK}")
    if hn and hb and hn[0] < hb[0] - HOLDOUT_SLACK:
        vetoes.append(f"held-out {hn[0]} < {hb[0]}-{HOLDOUT_SLACK}")
    if v2n and v2b and v2n[0] < v2b[0] - V2_SLACK:
        vetoes.append(f"v2 {v2n[0]} < {v2b[0]}-{V2_SLACK}")
    if result.get("stable_total", -1) < f_stable - 1:
        vetoes.append(f"stable {result.get('stable_total')} < {f_stable}-1")
    if result.get("strict_total", -1) < f_strict - 1:
        vetoes.append(f"strict {result.get('strict_total')} < {f_strict}-1")
    fv = fluency_veto(result, prev, fluency_margin, fluency_cap)
    if fv:
        vetoes.append(fv)
    if vetoes:
        result["keep_rule"] = "vetoed: " + ", ".join(vetoes)
        return False
    if en[0] > eb[0]:
        result["keep_rule"] = "v1"
        return True
    if v2n and v2b and v2n[0] >= v2b[0] + V2_GAIN:
        result["keep_rule"] = "v2"
        return True
    result["keep_rule"] = "no win: v1 not above best, v2 not +%d" % V2_GAIN
    return False


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="one nightly nami-lm experiment")
    ap.add_argument("--budget-min", type=float, default=20,
                    help="train.py wall-clock budget in minutes (default 20; also "
                         "capped by --gpu-max-min); the compiler trainer uses --epochs")
    # Cosine length stays 60 epochs on the GPU too. HYP74 stretched the
    # cosine over the whole budget (239 ep) and scored worse than the fixed
    # 60 (strict 37 vs 38); cosine length has an optimum for d96 on this
    # corpus, not "longer is better". With CL a 90-min run reaches 60 epochs
    # in well under 10 minutes and spends the rest at the lr floor, which
    # costs nothing but also gains little. The GPU's real win is that a
    # cosine sweep (60/120/240) now fits in one night: pass --cosine-epochs.
    ap.add_argument("--size", choices=tuple(SIZES),
                    default=os.environ.get("NAMI_SIZE") or DEFAULT_SIZE,
                    help="recipe preset for --stage1 / --ngc / --epochs / --cosine-epochs "
                         "when those are not given: 5p5m = 5.5 M QA30/cos15, 1p3m = "
                         "1.3 M QA65/cos30 (default $NAMI_SIZE or %s)" % DEFAULT_SIZE)
    ap.add_argument("--cosine-epochs", type=int, default=None,
                    help="LR cosine length in epochs (default: the --size preset's when "
                         "fine-tuning from a stage-1, else 60); 0 = train.py's budget formula")
    ap.add_argument("--stage1", default=os.environ.get("NAMI_STAGE1") or None,
                    help="fine-tune from this stage-1 dir (model_weights.json + "
                         "tokenizer_vocab.json); default $NAMI_STAGE1, else the --size "
                         "preset's; 'none' = from scratch")
    ap.add_argument("--label", default="nightly")
    ap.add_argument("--seed", type=int, default=None, help="NAMI_SEED override")
    ap.add_argument("--threads", default="3",
                    help="OMP/BLAS threads (default 3: two machine-check crashes "
                         "on 2026-12-14 came under full CPU load)")
    ap.add_argument("--no-synth", action="store_true",
                    help="train on the existing data/phase0_qa.jsonl")
    ap.add_argument("--cooldown-min", type=float, default=cooldown_default(),
                    help="idle minutes between train.py and eval.py (default "
                         "$NAMI_COOLDOWN_MIN or %g; 0 = off)" % COOLDOWN_MIN)
    ap.add_argument("--trainer", choices=TRAINERS,
                    default=os.environ.get("NAMI_TRAINER", "compiler"),
                    help="compiler = numpy-grad-compiler GPU step from --ngc, falls "
                         "back to numpy on failure; numpy = train.py "
                         "(default $NAMI_TRAINER or compiler)")
    ap.add_argument("--epochs", type=int,
                    default=env_default("NAMI_TRAIN_EPOCHS", None, int),
                    help="compiler trainer: epochs to train (default $NAMI_TRAIN_EPOCHS, "
                         "else the --size preset's: 30 for 5p5m, %d for 1p3m)" % COMPILER_EPOCHS)
    ap.add_argument("--ngc", type=Path,
                    default=Path(os.environ["NAMI_NGC"]) if os.environ.get("NAMI_NGC") else None,
                    help="pinned numpy-grad-compiler checkout (default $NAMI_NGC, else the "
                         "--size preset's: D:/nami-lm-5p5m/ngc for 5p5m, %s for 1p3m)" % NGC_DIR)
    ap.add_argument("--gpu-max-min", type=float, default=GPU_MAX_MIN,
                    help="GPU minutes per night, all training attempts together "
                         "(default %g); numpy training is capped to fit" % GPU_MAX_MIN)
    ap.add_argument("--lock-wait-min", type=float, default=60.0,
                    help="wait at most this long for %s (default 60)" % GPU_LOCK)
    ap.add_argument("--fluency-margin", type=float,
                    default=env_default("NAMI_FLUENCY_MARGIN", FLUENCY_MARGIN, float),
                    help="fluency veto: REVERT below min(best fluency, --fluency-cap) "
                         "minus this (default $NAMI_FLUENCY_MARGIN or %g)" % FLUENCY_MARGIN)
    ap.add_argument("--fluency-cap", type=float,
                    default=env_default("NAMI_FLUENCY_CAP", FLUENCY_CAP, float),
                    help="fluency veto: cap on the best fluency it is measured from "
                         "(default $NAMI_FLUENCY_CAP or %g)" % FLUENCY_CAP)
    ap.add_argument("--no-fluency-veto", action="store_true",
                    default=os.environ.get("NAMI_FLUENCY_VETO", "1").strip() in ("0", "off", "no", "false"),
                    help="turn the fluency veto off (also $NAMI_FLUENCY_VETO=0)")
    ap.add_argument("--ignore-stop", action="store_true")
    ap.add_argument("--save-run", default=None,
                    help="also copy this run's checkpoint to runs/<name>/, KEEP or not")
    return ap


def main() -> int:
    a = parser().parse_args()
    apply_size(a)
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]

    if (HERE / "STOP").exists() and not a.ignore_stop:
        print("NIGHTLY PAUSED — STOP file present (delete it, or --ignore-stop)")
        return 0

    LOGS.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    report_unfinished()
    ts = time.strftime("%Y%m%d-%H%M%S")
    log_path = LOGS / f"nightly-{ts}.log"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
               PYTHONFAULTHANDLER="1",
               NAMI_TIME_BUDGET_MIN=str(a.budget_min),
               OMP_NUM_THREADS=a.threads, OPENBLAS_NUM_THREADS=a.threads,
               MKL_NUM_THREADS=a.threads)
    stage1, a.model_cfg = None, None
    if a.stage1 and a.stage1.lower() != "none":
        stage1 = Path(a.stage1)
        stage1 = stage1 if stage1.is_absolute() else HERE / stage1
        try:
            env, a.model_cfg = stage1_model_env(stage1, stage1_env(stage1, env))
        except (FileNotFoundError, ValueError) as e:
            print(f"NIGHTLY FAIL {e}")
            return 1
    a.stage1_dir = stage1
    a.ngc = a.ngc if a.ngc.is_absolute() else HERE / a.ngc
    a.cosine_epochs = cosine_for(a.cosine_epochs, stage1 is not None)
    if a.cosine_epochs:
        env["NAMI_COSINE_EPOCHS"] = str(a.cosine_epochs)
    if a.seed is not None:
        env["NAMI_SEED"] = str(a.seed)
    t0 = time.time()
    result = {"ts": time.strftime("%Y-%m-%d %H:%M"), "label": a.label,
              "budget_min": a.budget_min, "log": str(log_path.relative_to(HERE)),
              "seed": int(env.get("NAMI_SEED", "42")),
              "cosine_epochs": a.cosine_epochs,
              "dtype": env.get("NAMI_DTYPE", "float32"),
              "trainer_requested": a.trainer,
              "size": a.size, "model": model_tag(a.model_cfg),
              "ngc": str(a.ngc)}
    if stage1 is not None:
        result["stage1"] = str(stage1.relative_to(HERE) if stage1.is_relative_to(HERE) else stage1)
        result["stage1_md5"] = hashlib.md5(
            (stage1 / "model_weights.json").read_bytes()).hexdigest()[:10]
        result["lr"] = env["NAMI_LR"]

    print(f"NIGHTLY {result['ts']} START [{a.label}] pid {os.getpid()} "
          f"budget {a.budget_min:g}m threads {a.threads} size {a.size} "
          f"model {result['model']} trainer {a.trainer}"
          f"{f' ep {a.epochs}' if a.trainer == 'compiler' else ''} "
          f"cos {a.cosine_epochs} log {result['log']}",
          flush=True)
    CURRENT.write_text(json.dumps({**result, "pid": os.getpid()},
                                  ensure_ascii=False), encoding="utf-8")
    try:
        return run(a, result, env, log_path, t0)
    finally:
        CURRENT.unlink(missing_ok=True)


def run(a, result, env, log_path, t0) -> int:
    py = sys.executable
    with open(log_path, "w", encoding="utf-8") as log:
        if not a.no_synth:
            root = clawd_root()
            if root:
                env["NAMI_CLAWD"] = root
            result["clawd"] = root
            if sh([py, "-u", "synthesize_qa.py"], log, env, 600) != 0:
                print(f"NIGHTLY FAIL synthesize_qa.py — see {log_path}")
                return 1
        if a.stage1_dir is not None:  # frozen vocab: drop rows it can't encode
            vocab = json.loads((a.stage1_dir / "tokenizer_vocab.json").read_text(
                encoding="utf-8"))["vocab"]
            kept, dropped, ex = filter_to_vocab(CORPUS, vocab)
            result["vocab_dropped_rows"] = dropped
            log.write(f"\n$ stage-1 vocab filter: kept {kept}, dropped {dropped} "
                      f"rows with tokens outside {a.stage1_dir / 'tokenizer_vocab.json'}\n"
                      + "".join(f"  dropped: {t}\n" for t in ex))
            log.flush()
        result["corpus_md5"] = hashlib.md5(CORPUS.read_bytes()).hexdigest()[:10]

        # GPU lock, deadline, 95 C stop and the compiler -> numpy fallback: train().
        err = train(a, log, env, log_path, result)
        if err:
            print(f"NIGHTLY {result['ts']} FAIL {err} [trainer {result.get('trainer')}] "
                  f"— see {log_path}")
            return 1

        result["cooldown_min"] = a.cooldown_min
        cooldown(a.cooldown_min, log)
        log.write("\n$ eval.py\n")
        log.flush()
        ev = subprocess.run([py, "-u", "eval.py"], cwd=HERE, env=env,
                            capture_output=True, text=True, encoding="utf-8")
        log.write(ev.stdout + ev.stderr)

        # Exam axis: the new checkpoint (repo root) and runs/best, same items.
        for tag, d in (("new", HERE), ("best", BEST)):
            if not (d / "model_weights.json").exists():
                continue
            ex = subprocess.run([py, "-u", "exam.py", str(d)], cwd=HERE, env=env,
                                capture_output=True, text=True, encoding="utf-8")
            log.write(f"\n$ exam.py {d}  [{tag}]\n" + ex.stdout + ex.stderr)
            m = re.search(r"^exam_summary=(\{.*\})$", ex.stdout, re.M)
            if m:
                e = json.loads(m.group(1))
                result[f"exam_{tag}"] = [e["exam_total"], e["exam_all"]]
                result[f"exam_{tag}_holdout"] = [e["exam_holdout"], e["exam_holdout_all"]]
            # Exam v2 (420 items, 2026-12-16): part of the keep rule, see decide().
            ex2 = subprocess.run([py, "-u", "exam.py", "--v2", "--quiet", str(d)], cwd=HERE,
                                 env=env, capture_output=True, text=True, encoding="utf-8")
            log.write(f"\n$ exam.py --v2 {d}  [{tag}]\n" + ex2.stdout + ex2.stderr)
            m = re.search(r"^exam2_summary=(\{.*\})$", ex2.stdout, re.M)
            if m:
                e2 = json.loads(m.group(1))
                result[f"exam2_{tag}"] = [e2["exam2_total"], e2["exam2_all"]]
                result[f"exam2_{tag}_kind"] = e2["by_kind"]

        # Fluency (fluency.py, 2026-12-16): free-writing score 0-100 on CPU.
        # Part of the keep rule since 2026-12-25: see fluency_veto().
        for tag, d in (("new", HERE), ("best", BEST)):
            if not (d / "model_weights.json").exists():
                continue
            try:
                fl = subprocess.run([py, "-u", "fluency.py", "--quiet", str(d)],
                                    cwd=HERE, env=dict(env, NAMI_DEVICE="cpu"),
                                    capture_output=True, text=True,
                                    encoding="utf-8", timeout=1800)
            except subprocess.TimeoutExpired:
                log.write(f"\n$ fluency.py {d}  [{tag}]  timed out\n")
                continue
            log.write(f"\n$ fluency.py {d}  [{tag}]\n" + fl.stdout + fl.stderr)
            m = re.search(r"^fluency_summary=(\{.*\})$", fl.stdout, re.M)
            if m:
                result[f"fluency_{tag}"] = json.loads(m.group(1))["fluency"]

    text = log_path.read_text(encoding="utf-8")
    m = re.search(r"^eval_summary=(\{.*\})$", text, re.M)
    if not m:
        print(f"NIGHTLY FAIL no eval_summary — see {log_path}")
        return 1
    summ = json.loads(m.group(1))
    tot = re.findall(r"Total: [\d.]+s \| loss=([\d.]+) \| bpb=([\d.]+)", text)
    vocab = re.search(r"Vocab: (\d+) tokens", text)
    result.update({k: summ[k] for k in ("stable_total", "stable_all",
                                        "strict_total", "all_total",
                                        "any_hit_total")})
    result["loss"], result["bpb"] = (float(tot[-1][0]), float(tot[-1][1])) if tot else (None, None)
    try:  # train.py appends one row per run to experiments.jsonl
        last = (HERE / "experiments.jsonl").read_text(encoding="utf-8").splitlines()[-1]
        result["epochs"] = json.loads(last)["epochs"]
    except (OSError, IndexError, ValueError, KeyError):
        result["epochs"] = None
    result["vocab"] = int(vocab.group(1)) if vocab else None
    result["minutes"] = round((time.time() - t0) / 60, 1)

    prev = None
    if (BEST / "result.json").exists():
        prev = json.loads((BEST / "result.json").read_text(encoding="utf-8"))
    floor = json.loads(FLOOR.read_text(encoding="utf-8")) if FLOOR.exists() else {}
    keep = decide(result, prev, floor,
                  None if a.no_fluency_veto else a.fluency_margin, a.fluency_cap)
    f_stable, f_strict = result["floor"][:2]
    if keep:  # the floor only ever rises
        FLOOR.write_text(json.dumps({
            "stable_total": max(f_stable, result["stable_total"]),
            "strict_total": max(f_strict, result["strict_total"]),
            "exam_v1": max(floor.get("exam_v1", -1), (result.get("exam_new") or [-1])[0]),
            "updated": result["ts"], "from": result["label"]},
            ensure_ascii=False, indent=1), encoding="utf-8")
    result["verdict"] = "KEEP" if keep else "REVERT"
    if a.save_run:  # keep this run's checkpoint whatever the verdict
        d = RUNS / a.save_run
        d.mkdir(parents=True, exist_ok=True)
        for f in ARTIFACTS:
            shutil.copy2(HERE / f, d / f)
        shutil.copy2(CORPUS, d / "phase0_qa.jsonl")
        (d / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    if prev and prev.get("corpus_md5") != result["corpus_md5"]:
        result["note"] = "corpus changed since best"

    if keep:
        BEST.mkdir(exist_ok=True)
        for f in ARTIFACTS:
            shutil.copy2(HERE / f, BEST / f)
        shutil.copy2(CORPUS, BEST / "phase0_qa.jsonl")
        (BEST / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        # Put the best model (and its corpus, so eval/chat tokenizers match)
        # back at the repo root; this run stays only in history + the log.
        for f in ARTIFACTS:
            shutil.copy2(BEST / f, HERE / f)
        shutil.copy2(BEST / "phase0_qa.jsonl", CORPUS)

    with open(RUNS / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")

    best_s = (f"{prev['stable_total']}/{prev['stable_all']}" if prev else "none")
    bpb_s = f"{result['bpb']:.4f}" if result["bpb"] is not None else "?"
    print(f"NIGHTLY {result['ts']} {result['verdict']} "
          f"stable {result['stable_total']}/{result['stable_all']} (best {best_s}) "
          f"strict {result['strict_total']}/{result['all_total']} "
          f"exam {'/'.join(map(str, result.get('exam_new') or ['?']))} "
          f"(best {'/'.join(map(str, result.get('exam_best') or ['?']))}"
          f") v2 {'/'.join(map(str, result.get('exam2_new') or ['?']))} "
          f"(best {'/'.join(map(str, result.get('exam2_best') or ['?']))}) "
          f"[{result.get('keep_rule', '')}] "
          f"fluency {result.get('fluency_new', '?')} (best {result.get('fluency_best', '?')}) "
          f"bpb {bpb_s} "
          f"ep {result['epochs']} {result['minutes']:.0f}m "
          f"trainer {result.get('trainer', '?')} {result.get('train_s', '?')}s "
          f"{('(' + result['fallback'][:80] + ') ') if result.get('fallback') else ''}"
          f"size {a.size} [{a.label}] {result.get('note', '')}".rstrip())
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except SystemExit:
        raise
    except BaseException:
        print(f"NIGHTLY {time.strftime('%Y-%m-%d %H:%M')} CRASH nightly.py\n"
              + traceback.format_exc().rstrip(), flush=True)
        rc = 1
    sys.exit(rc)
