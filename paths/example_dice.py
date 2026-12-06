"""
An example lesson file. Every .py file in this paths/ folder that defines PATH becomes a learning path
on the home screen. Copy this file, rename it, and teach something. See docs/WRITING_LESSONS.md.
"""
import random

from tlm.learn import Chapter, Path, R, Step
from tlm.ui import C


def roll(n):
    """Roll two dice n times and count the totals."""
    counts = [0] * 13
    for _ in range(n):
        counts[random.randint(1, 6) + random.randint(1, 6)] += 1
    return counts


def dice_chapter(app):
    ctx = {"counts": None}

    def run():                       # an experiment: a generator updates ctx, the screen redraws between yields
        ctx["counts"] = [0] * 13
        for _ in range(100):
            for t, c in enumerate(roll(200)):
                ctx["counts"][t] += c
            yield

    def view():                      # what the live panel shows, rebuilt every frame
        r = R().text("Roll two dice thousands of times. Why is 7 the most common total? Enter to roll.")
        c = ctx["counts"]
        if c:
            top = max(c)
            r.gap()
            for total in range(2, 13):
                r.bar(f"total {total:>2}", c[total] / top, f"{c[total]:,}", ["cyan", "purple"], 9)
            r.gap().note("Six ways to make 7 (1+6, 2+5, …) but only one way to make 2 or 12.")
        return r

    return [Step("Two dice (try it!)", "", roll, ("random.randint(1, 6) + random.randint(1, 6)",),
                 view=view, act=run, label="roll 20,000 times")]


PATH = Path("dice", "Example: probability", "⚄", C["pink"],
            "a tiny example path: copy paths/example_dice.py to make your own",
            [Chapter("dice", "Two dice", "why 7 wins", C["pink"], dice_chapter, n=1)],
            "This path comes from paths/example_dice.py. Every file in paths/ becomes a path like this one.")
