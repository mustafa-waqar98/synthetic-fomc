"""Sanity checks on the committee mechanism. Run: python tests/test_mc.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import committee_mc as mc  # noqa: E402
import guards  # noqa: E402

HOLD, HIKE = [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]
NONE = [0, 0, 0, 0, 0]


def run(S, D, chair=0, n=4000, beta=0.0):
    S = [np.array([s]) for s in S]
    D = [np.array([d]) for d in D]
    return mc.simulate(S, D, chair, n, beta, np.random.default_rng(1))


def test_unanimous():
    dec, dis, _ = run([HIKE] * 12, [NONE] * 12)
    assert (dec == 3).all() and dis.sum() == 0


def test_chair_needs_a_majority():
    # chair wants hold, 11 others want a hike and will certainly dissent from hold -> hike, chair does not dissent
    dec, dis, _ = run([HOLD] + [HIKE] * 11, [NONE] + [[0, 0, 1, 0, 0]] * 11)
    assert (dec == 3).all() and dis.sum() == 0


def test_chair_wins_if_others_go_along():
    # same preferences, but nobody is willing to dissent -> the Chair's hold passes, with no dissents
    dec, dis, _ = run([HOLD] + [HIKE] * 11, [NONE] * 12)
    assert (dec == 2).all() and dis.sum() == 0


def test_hawk_minority_dissents():
    # 3 hawks who always dissent from hold, 9 doves for hold -> hold with exactly 3 dissents
    dec, dis, _ = run([HOLD] * 9 + [HIKE] * 3, [NONE] * 9 + [[0, 0, 1, 0, 0]] * 3)
    assert (dec == 2).all() and (dis.sum(1) == 3).all() and dis[:, :9].sum() == 0


def test_no_dissent_from_own_preference():
    dec, dis, pref = run([[0, .2, .5, .3, 0]] * 12, [[0, .2, .5, .3, 0]] * 12, beta=0.5)
    member_pref = pref[np.arange(len(dec))[:, None], np.arange(12)[None, :]]
    assert not (dis & (member_pref == dec[:, None])).any()


def test_leak_scan():
    assert guards.find_leaks("- Payrolls on Nov 7 rose", "2026-11-03")
    assert not guards.find_leaks("- October jobs report is due Nov 6.", "2026-11-03")
    assert not guards.find_leaks('"ended on December 1." (2025-11-03)', "2026-11-03")
    assert guards.find_market("CME FedWatch shows 80%")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
