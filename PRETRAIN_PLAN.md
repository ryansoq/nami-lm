# Two-stage training plan: sentences first, then Q&A (draft, 2026-12-15)

Not wired into the nightly. Nothing here runs until we decide to test it.

## Why

Since the 2026-12-15 experiments nami-lm gets the first clause of an answer right and then falls
apart: 「蒸餾是小模型學大模式算回答」. About 2,000 Q&A rows (~150 KB) is too little text to learn
word order, and the bigger model (d_model 128) had nothing extra to learn from. Exp7/Exp8 mixed
~300 daily sentences in at weight 1.0, which did not help: they are a small share of the data, and
the Q&A rows dominate the loss. The idea is to learn the language first on lots of plain sentences,
then learn the answers.

## Data

| Source | Size | Licence | Status |
|---|---|---|---|
| `gen_sentences.py` → `data/gen_sentences.txt` | 50,000 unique lines, ~15 chars each, 620 distinct characters | ours | ready (regenerate with `python gen_sentences.py`, seed 20261215; not in git) |
| `D:\Nami\memory\nami-lm-corpus\daily-2026-12-15.txt` | 302 lines | ours | ready |
| `D:\Nami\memory\nami-lm-corpus\ocean-2026-12-15.txt` | 20 lines, written by Nami | ours | ready |
| Tatoeba Mandarin sentences | tens of thousands of short everyday sentences, mixed Simplified/Traditional | CC BY 2.0 FR (some CC0) | not downloaded |
| zh Wikipedia | very large, encyclopedic | CC BY-SA 4.0 | not downloaded |

None of the generated lines contains an exam or held-out question (checked in `gen_sentences.py`
and again on the full file). Apply the same filter to any outside source.

### Open source 1 (recommended first): Tatoeba

Short, everyday, conversational sentences, which is the register we want.

- Fetch: the per-language export `https://downloads.tatoeba.org/exports/per_language/cmn/cmn_sentences.tsv.bz2`
  (columns: id, lang, text). Check the URL and the licence page `https://tatoeba.org/en/downloads` before downloading.
- Licence: CC BY 2.0 FR by default; some sentences are CC0. Keep the sentence ids and credit
  "Tatoeba (tatoeba.org), CC BY 2.0 FR" in the corpus README.
- Clean:
  1. Convert to Taiwan Traditional with OpenCC `s2twp` (Apache-2.0, `pip install opencc-python-reimplemented`).
  2. Keep lines of 4 to 40 characters that are mostly CJK; drop lines with Latin words, digits-only
     fragments, or brackets.
  3. Normalise punctuation to full-width (，。？！).
  4. Dedupe against itself and against `gen_sentences.txt`. Drop any line containing an exam or held-out question.
  5. Write to `data/tatoeba_zh_tw.txt`, one sentence per line.

### Open source 2: zh Wikipedia slice

Much more text, but encyclopedic register, long sentences, and many rare characters (they would
grow the char-level vocab a lot).

- Fetch: `https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2` (several GB),
  or the Hugging Face `wikimedia/wikipedia` dataset, `zh` config (parquet). Take a slice, e.g. the
  first 20,000 articles.
- Licence: CC BY-SA 4.0 (text is also GFDL). Share-alike applies to the cleaned text we
  redistribute: keep it in its own file with attribution ("Wikipedia contributors, CC BY-SA 4.0")
  and do not mix it into files under another licence.
- Clean:
  1. Extract plain text with WikiExtractor (MIT).
  2. Convert to Taiwan Traditional with OpenCC `s2twp`.
  3. Split on 。！？.
  4. Keep sentences of 6 to 40 characters with no brackets, Latin or digits.
  5. Keep only sentences whose characters are all in the top ~3,000 most frequent characters.
  6. Dedupe, then apply the exam filter.

## Stage 1: pretrain on sentences

- Corpus: `gen_sentences.txt` + daily + ocean (+ Tatoeba later) as `{"text"}` rows, no Q&A.
- Tokenizer: build the char-level vocab once from the union of the stage-1 sentences and the full
  Q&A corpus, and save it. Both stages must use the same vocab, or the embeddings won't line up.
- Model: d_model 128, 8 heads, 4 layers, context 64 (the current runs/best size).
- Budget: 50k lines ≈ 6,250 batches per epoch at batch 8. At ~40 ms/step (d128 on the GPU) that is
  ~4 minutes per epoch, so 40 minutes gives about 10 epochs. Use the normal cosine schedule over
  those epochs, lr 0.002.
- Check: loss/bpb on held-out generated lines, plus a few prompts like 「因為下雨，所以」 to see whether
  the continuation stays grammatical.

## Stage 2: fine-tune on Q&A

- Start from the stage-1 weights.
- Corpus: the normal Q&A corpus (`synthesize_qa.py`, including the curated teacher files), plus a
  ~10% replay of stage-1 sentences so the grammar is not forgotten.
- lr 0.0005 (a quarter of stage 1), short warmup, cosine over ~60 epochs or 20 minutes.
- Evaluate with the usual `eval.py` + `exam.py`; compare held-out, exam, stable and strict against
  runs/best (Exp8: held-out 7/13, exam 103/122, stable 45/47, strict 47/51) and against a same-time
  control run (Q&A only from scratch, so the extra training time is not the reason for any gain).

## Code needed (tomorrow, outside the nightly)

- `train.py`:
  - `NAMI_CORPUS=<path>` to train on a given jsonl.
  - `NAMI_VOCAB=<path>` to load a frozen vocab instead of building one from the corpus.
  - `NAMI_INIT=<model_weights.json>` to start from saved weights.
  - `NAMI_LR` to set the learning rate.
- A small driver script (e.g. `two_stage.py`) that:
  1. Builds the stage-1 jsonl and the shared vocab.
  2. Runs stage 1, then stage 2.
  3. Runs eval and exam.
  4. Saves everything under `runs/two-stage-<date>/` without touching runs/best.

  Promote it to runs/best by hand only if it beats runs/best under the keep rule (exam and held-out not lower).
- Run it via WMI like the nightly experiments: about 40 + 20 minutes, so start it in a slot of at least 70 minutes.

## Success criteria

- Held-out ≥ 9/13 and exam ≥ 103/122, with stable/strict no more than 1 below the floor.
- Second halves of answers visibly more grammatical on the 10 fixed prompts. Spot-check by eye:
  the keyword exam can't see this.

## Result, 2026-12-15 (generated sentences only, no Tatoeba/Wikipedia)

- Stage 1: d128/8 heads/ctx 64, 36 min on data/stage1.jsonl (gen_sentences + daily/ocean, 50,279 rows).
  - Shared vocab: 4354 tokens.
  - 11 epochs, final loss 0.838, bpb 0.403. Saved to runs/twostage/stage1/.
- Stage 2, run 1 (`--cosine-epochs 0`): train.py's budget formula picked 20 epochs, so lr was 0 for the last 2/3 of the run.
  - Stable 25/47, strict 26/51, exam 78/122, held-out 4/13. REVERT. Saved in runs/twostage-run1-cos20/.
- Stage 2, run 2 (`--cosine-epochs 60`, lr 0.0005, ~10% replay, 15 min): stable 43/47, strict 44/51, exam 91/122, fixed 8/10, held-out 5/13.
  - REVERT. Exp8 (103/122, 7/13) stays runs/best. Saved in runs/twostage-final/.
- Free-form text:
  - Stage 1 writes clean first clauses: 因為下雨 → 了，所以小玲改天再去公園。
  - After the fine-tune, answer tails were no more grammatical than Exp8's.
  - Exp8 already gives the same first clause on these prompts.
- Pitfall: with NAMI_INIT, pass `--cosine-epochs 60`. Never use 0.
