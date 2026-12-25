"""nightly.decide(): the 2026-12-16 keep rule (exam v1 + v2, vetoes, floors)
and the 2026-12-25 fluency veto."""
import os
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nightly  # noqa: E402

BEST = {"stable_total": 45, "strict_total": 48, "label": "best"}
FLOOR = {"stable_total": 45, "strict_total": 48}


def run(v1=108, ho=8, v2=84, st=45, sx=48, b_v1=108, b_ho=8, b_v2=84, **kw):
    r = {"exam_new": [v1, 122], "exam_best": [b_v1, 122],
         "exam_new_holdout": [ho, 13], "exam_best_holdout": [b_ho, 13],
         "stable_total": st, "strict_total": sx}
    if v2 is not None:
        r["exam2_new"] = [v2, 420]
    if b_v2 is not None:
        r["exam2_best"] = [b_v2, 420]
    r.update(kw)
    return r


def decide(r, prev=BEST, floor=FLOOR):
    return nightly.decide(r, prev, dict(floor)), r["keep_rule"]


class KeepRule(unittest.TestCase):
    def test_first_run_kept(self):
        self.assertEqual(decide(run(), prev=None, floor={}), (True, "first run"))

    def test_v1_win(self):
        self.assertEqual(decide(run(v1=109)), (True, "v1"))

    def test_v1_tie_is_not_a_win(self):
        keep, why = decide(run(v1=108, v2=98))
        self.assertFalse(keep)
        self.assertTrue(why.startswith("no win"), why)

    def test_v2_win_needs_plus_15(self):
        self.assertEqual(decide(run(v1=103, v2=99)), (True, "v2"))
        self.assertFalse(decide(run(v1=103, v2=98))[0])

    def test_lucky_v1_with_v2_collapse_vetoed(self):
        keep, why = decide(run(v1=110, v2=68))
        self.assertFalse(keep)
        self.assertIn("v2 68", why)
        self.assertTrue(decide(run(v1=110, v2=69))[0])  # exactly best - 15 is allowed

    def test_v1_slack(self):
        self.assertTrue(decide(run(v1=97, v2=120))[0])   # 108 - 11
        keep, why = decide(run(v1=96, v2=120))
        self.assertFalse(keep)
        self.assertIn("v1 96", why)

    def test_v1_floor_stops_ratchet(self):
        # best is 100 after a v2 KEEP, but 110 was kept once: veto below 99
        floor = dict(FLOOR, exam_v1=110)
        self.assertFalse(decide(run(v1=98, v2=120, b_v1=100), floor=floor)[0])
        self.assertTrue(decide(run(v1=99, v2=120, b_v1=100), floor=floor)[0])

    def test_holdout_slack(self):
        self.assertTrue(decide(run(v1=109, ho=6))[0])
        keep, why = decide(run(v1=109, ho=5))
        self.assertFalse(keep)
        self.assertIn("held-out", why)

    def test_stable_strict_floor(self):
        self.assertTrue(decide(run(v1=109, st=44, sx=47))[0])
        self.assertFalse(decide(run(v1=109, st=43))[0])
        keep, why = decide(run(v1=109, sx=46))
        self.assertFalse(keep)
        self.assertIn("strict", why)

    def test_floor_uses_best_when_higher(self):
        prev = dict(BEST, strict_total=50)
        self.assertFalse(decide(run(v1=109, sx=48), prev=prev)[0])

    def test_missing_v2_falls_back_to_v1(self):
        self.assertEqual(decide(run(v1=109, v2=None)), (True, "v1"))
        self.assertEqual(decide(run(v1=109, b_v2=None)), (True, "v1"))
        self.assertFalse(decide(run(v1=100, v2=None, b_v2=None))[0])

    def test_missing_v1_never_kept(self):
        r = run()
        del r["exam_new"]
        self.assertEqual(decide(r), (False, "no exam v1 score"))

    def test_stable_strict_alone_no_longer_win(self):
        prev = dict(BEST, stable_total=44, strict_total=45)
        keep, _ = decide(run(v1=108, v2=84, st=47, sx=51), prev=prev,
                         floor={"stable_total": 44, "strict_total": 45})
        self.assertFalse(keep)

    def test_replay_2026_12_16(self):
        # teacher-teach-s43 vs runs/best teacher-base-s42: old rule REVERT
        # (v1 102 < 108); v2 103 vs 84 is +19, within every slack -> KEEP.
        self.assertEqual(decide(run(v1=102, ho=8, v2=103, st=45, sx=47)), (True, "v2"))
        # teacher-teach-s42 (v2 92 = +8) and teach-s44 (v2 87): not enough.
        self.assertFalse(decide(run(v1=105, ho=10, v2=92, st=45, sx=48))[0])
        self.assertFalse(decide(run(v1=103, ho=10, v2=87, st=45, sx=47))[0])
        # E6-long mix s43 (v1 91, held-out 6, v2 52) vs best e1-fixed-s44.
        keep, why = decide(run(v1=91, ho=6, v2=52, b_v1=107, b_ho=8, b_v2=81),
                           floor={"stable_total": 45, "strict_total": 47})
        self.assertFalse(keep)
        self.assertIn("v1 91", why)


# The 12/25 03:03 nightly summary line: KEEP on v1 with fluency 59.9 vs 76.9.
LINE_1225 = ("NIGHTLY 2026-12-25 03:03 KEEP stable 45/47 (best 45/47) strict 47/51 "
             "exam 113/122 (best 110/122) v2 202/420 (best 133/420) [v1] fluency 59.9 "
             "(best 76.9) bpb 0.0620 ep 30 10m trainer compiler 153s size 5p5m [nightly]")
LINE_1224 = ("NIGHTLY 2026-12-24 03:03 REVERT stable 44/47 (best 45/47) strict 46/51 "
             "exam 116/122 (best 110/122) v2 202/420 (best 133/420) [vetoed: strict 46 < 48-1] "
             "fluency 65.2 (best 76.9) bpb 0.0619 ep 30 10m trainer compiler 155s size 5p5m")


def from_summary(line):
    """A decide() input rebuilt from a NIGHTLY summary line (it has no held-out)."""
    m = re.search(r"stable (\d+)/\d+ .*strict (\d+)/\d+ exam (\d+)/\d+ \(best (\d+)/\d+\) "
                  r"v2 (\d+)/\d+ \(best (\d+)/\d+\).*fluency ([\d.]+) \(best ([\d.]+)\)", line)
    assert m, line
    st, sx, v1, b_v1, v2, b_v2 = map(int, m.groups()[:6])
    r = run(v1=v1, v2=v2, st=st, sx=sx, b_v1=b_v1, b_v2=b_v2,
            fluency_new=float(m.group(7)), fluency_best=float(m.group(8)))
    del r["exam_new_holdout"], r["exam_best_holdout"]
    return r


class FluencyVeto(unittest.TestCase):
    def test_best_76_9_is_capped_at_72(self):
        # limit = min(76.9, 72) - 3 = 69
        self.assertEqual(decide(run(v1=109, fluency_new=68.9, fluency_best=76.9)),
                         (False, "vetoed: fluency 68.9 < 69"))
        self.assertEqual(decide(run(v1=109, fluency_new=69.0, fluency_best=76.9)),
                         (True, "v1"))

    def test_best_59_9_is_below_the_cap(self):
        # limit = min(59.9, 72) - 3 = 56.9
        self.assertEqual(decide(run(v1=109, fluency_new=56.8, fluency_best=59.9)),
                         (False, "vetoed: fluency 56.8 < 56.9"))
        self.assertEqual(decide(run(v1=109, fluency_new=56.9, fluency_best=59.9)),
                         (True, "v1"))

    def test_no_best_fluency_skips(self):
        self.assertEqual(decide(run(v1=109, fluency_new=10.0)), (True, "v1"))
        self.assertEqual(decide(run(v1=109, fluency_new=10.0, fluency_best="?")),
                         (True, "v1"))

    def test_no_new_fluency_skips(self):
        self.assertEqual(decide(run(v1=109, fluency_best=76.9)), (True, "v1"))

    def test_best_falls_back_to_recorded_fluency(self):
        prev = dict(BEST, fluency_new=76.9)  # runs/best/result.json
        self.assertEqual(decide(run(v1=109, fluency_new=59.9), prev=prev),
                         (False, "vetoed: fluency 59.9 < 69"))

    def test_joins_the_other_vetoes(self):
        self.assertEqual(decide(run(v1=109, sx=46, fluency_new=59.9, fluency_best=76.9)),
                         (False, "vetoed: strict 46 < 48-1, fluency 59.9 < 69"))

    def test_margin_cap_and_off(self):
        def keep(margin, cap=72.0):
            r = run(v1=109, fluency_new=59.9, fluency_best=76.9)
            return nightly.decide(r, BEST, dict(FLOOR), margin, cap)
        self.assertFalse(keep(3))
        self.assertFalse(keep(10))        # limit 62
        self.assertTrue(keep(13))         # limit 59
        self.assertTrue(keep(3, cap=62))  # limit 59
        self.assertTrue(keep(None))       # veto off

    def test_cli_and_env(self):
        a = nightly.parser().parse_args([])
        self.assertEqual((a.fluency_margin, a.fluency_cap, a.no_fluency_veto), (3.0, 72.0, False))
        a = nightly.parser().parse_args(["--fluency-margin", "5", "--fluency-cap", "70",
                                         "--no-fluency-veto"])
        self.assertEqual((a.fluency_margin, a.fluency_cap, a.no_fluency_veto), (5.0, 70.0, True))
        old = {k: os.environ.get(k) for k in ("NAMI_FLUENCY_MARGIN", "NAMI_FLUENCY_CAP",
                                              "NAMI_FLUENCY_VETO")}
        try:
            os.environ.update(NAMI_FLUENCY_MARGIN="4", NAMI_FLUENCY_CAP="bad",
                              NAMI_FLUENCY_VETO="0")
            a = nightly.parser().parse_args([])
            self.assertEqual((a.fluency_margin, a.fluency_cap, a.no_fluency_veto),
                             (4.0, 72.0, True))
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_replay_2026_12_25_now_reverts(self):
        self.assertEqual(decide(from_summary(LINE_1225)),
                         (False, "vetoed: fluency 59.9 < 69"))

    def test_replay_2026_12_24(self):
        keep, why = decide(from_summary(LINE_1224))
        self.assertFalse(keep)
        self.assertEqual(why, "vetoed: strict 46 < 48-1, fluency 65.2 < 69")


if __name__ == "__main__":
    unittest.main()
