"""exam.py --assistant: assistant v0 classification bank + ack format (2026-12-18)."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import assistant_choice_items as ac  # noqa: E402
import exam  # noqa: E402

STAGE1_VOCAB = ROOT / "runs" / "stage1" / "tokenizer_vocab.json"
BEST = ROOT / "runs" / "best"
DRAFTS = Path("D:/Nami/memory/nami-lm-corpus-staging")


class Bank(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(ac.ITEMS), 120)
        self.assertEqual(len({m for m, _, _ in ac.ITEMS}), 120)
        self.assertEqual(Counter(t for _, t, _ in ac.ITEMS), {t: 30 for t in ac.TYPES})
        self.assertEqual(Counter(u for _, _, u in ac.ITEMS), {"急": 60, "不急": 60})
        self.assertTrue(all(u == "不急" for _, t, u in ac.ITEMS if t == "閒聊"))
        for _, t, u in ac.ITEMS:
            self.assertIn(t, ac.TYPES)
            self.assertIn(u, ac.URGENCY)

    def test_options_cover_labels(self):
        for styles, labels in ((ac.TYPE_OPTIONS, ac.TYPES), (ac.URGENCY_OPTIONS, ac.URGENCY)):
            for opts in styles.values():
                self.assertEqual(set(opts), set(labels))
                self.assertEqual(len(set(opts.values())), len(labels))

    def test_ack_heldout(self):
        self.assertEqual(len(ac.ACK_HELDOUT), 30)
        self.assertEqual(len(set(ac.ACK_HELDOUT)), 30)
        t = ac.ACK_HELDOUT[0]
        self.assertEqual(ac.ack_ok(ac.ack_reply(t), t), {"fmt": 1, "copy": 1})
        self.assertEqual(ac.ack_ok("收到，我會去做。", t), {"fmt": 1, "copy": 0})
        self.assertEqual(ac.ack_ok("很重要", t), {"fmt": 0, "copy": 0})

    def test_pronoun_flip(self):
        self.assertEqual(ac.ack_reply("提醒我明天帶傘"), "收到，我會提醒你明天帶傘。")
        self.assertEqual(ac.ack_reply("找一下我的筆"), "收到，我會找一下你的筆。")
        self.assertEqual(ac.ack_reply("告訴妳的老師"), "收到，我會告訴我的老師。")
        self.assertEqual(ac.ack_reply("整理今天的筆記"), "收到，我會整理今天的筆記。")
        r = ac.ack_reply("提醒我五點出門")
        self.assertEqual(ac.ack_ok(r, "提醒我五點出門"), {"fmt": 1, "copy": 1})
        self.assertEqual(ac.ack_ok("收到，我會提醒我五點出門。", "提醒我五點出門")["copy"], 0)

    @unittest.skipUnless(STAGE1_VOCAB.exists(), "no runs/stage1 vocab")
    def test_in_stage1_vocab(self):
        from train import WordTokenizer
        tok = WordTokenizer.load(str(STAGE1_VOCAB))
        texts = [m for m, _, _ in ac.ITEMS] + [ac.TYPE_FRAME, ac.URGENCY_FRAME]
        texts += [ac.ACK_PREFIX + t for t in ac.ACK_HELDOUT]
        texts += [ac.ack_reply(t) for t in ac.ACK_HELDOUT]
        for styles in (ac.TYPE_OPTIONS, ac.URGENCY_OPTIONS):
            for opts in styles.values():
                texts += list(opts.values())
        for x in texts:
            oov = [t for t in tok._tokenize(x) if t not in tok.token2id]
            self.assertEqual(oov, [], x)
        longest = max(len(tok.encode(ac.TYPE_FRAME.format(m))) for m, _, _ in ac.ITEMS)
        self.assertLess(longest, 40)  # room for the option in the 64-token window

    @unittest.skipUnless(DRAFTS.exists(), "no staging drafts dir")
    def test_drafts_do_not_leak_heldout(self):
        for p in DRAFTS.glob("assistant-v0-draft-*.jsonl"):
            with open(p, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            for r in rows:
                for t in ac.ACK_HELDOUT:
                    self.assertNotIn(t, r["q"] + r["a"], (p.name, r))
            msgs = {m for m, _, _ in ac.ITEMS}
            self.assertFalse(msgs & {r["q"] for r in rows}, p.name)

    @unittest.skipUnless(DRAFTS.exists(), "no staging drafts dir")
    def test_cls_drafts_do_not_overlap_bank(self):
        bank = [m for m, _, _ in ac.ITEMS]
        frames = [ac.TYPE_FRAME.format(m) for m in bank] + [ac.URGENCY_FRAME.format(m) for m in bank]
        for p in DRAFTS.glob("assistant-v0-cls-draft-*.jsonl"):
            with open(p, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            for r in rows:
                self.assertNotIn(r["q"], frames, (p.name, r))
                for m in bank:
                    self.assertNotIn(m, r["q"], (p.name, r))
                opts = [o for st in (ac.TYPE_OPTIONS, ac.URGENCY_OPTIONS) for d in st.values()
                        for o in d.values()]
                self.assertIn(r["a"], opts, (p.name, r))


class ClassifyItem(unittest.TestCase):
    OPTS = {"急": "急", "不急": "不急"}

    def fake_lp(self, table):
        return lambda prompt, a: table[(prompt, a)]

    def test_norm_and_pmi_can_disagree(self):
        f = "「{}」？"
        table = {  # (mean, sum, n)
            ("「x」？", "急"): (-1.0, -2.0, 2), ("「x」？", "不急"): (-0.9, -2.7, 3),
            ("「」？", "急"): (-1.0, -3.0, 2), ("「」？", "不急"): (-0.5, -1.5, 3),
        }
        r = exam.classify_item(self.fake_lp(table), f, "x", self.OPTS, "急")
        self.assertEqual(r["pred_norm"], "不急")
        self.assertEqual(r["ok_norm"], 0)
        # pmi: 急 -2 - -3 = 1 ; 不急 -2.7 - -1.5 = -1.2
        self.assertEqual(r["pred_pmi"], "急")
        self.assertEqual(r["ok_pmi"], 1)

    def test_tie_is_not_ok(self):
        table = {(p, a): (-1.0, -1.0, 1) for p in ("「x」？", "「」？") for a in ("急", "不急")}
        r = exam.classify_item(self.fake_lp(table), "「{}」？", "x", self.OPTS, "急")
        self.assertEqual((r["ok_norm"], r["ok_pmi"]), (0, 0))


@unittest.skipUnless((BEST / "model_weights.json").exists(), "no runs/best checkpoint")
class OnBest(unittest.TestCase):
    """Real checkpoint, CPU, likelihood only (no generation)."""

    def test_score_assistant(self):
        import contextlib
        import io
        import warnings
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            r = exam.score_assistant(BEST, quiet=True, gen=False)
        self.assertEqual(r["n"], 120)
        self.assertNotIn("ack", r)
        self.assertEqual(len(r["rows"]), 120 * 2 * 2)
        for task, labels in (("type", ac.TYPES), ("urgency", ac.URGENCY)):
            t = r["tasks"][task]
            for style in ("word", "sentence"):
                for sc in ("norm", "pmi"):
                    self.assertTrue(0 <= t[f"{style}_{sc}"] <= 120)
                    preds = t[f"{style}_{sc}_preds"]
                    self.assertEqual(sum(preds.values()), 120)
                    self.assertTrue(set(preds) <= set(labels))


if __name__ == "__main__":
    unittest.main()
