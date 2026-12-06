# Contributing to ZeroLab

Thanks for helping! ZeroLab is a terminal learning lab that has to run on a Raspberry Pi Zero 2 W, so a few
rules keep it fast, safe and friendly for beginners.

## Ways to help

- **Write a lesson or a whole path.** One Python file in `tlm/paths/` (built-in) or `paths/` (example/plugin).
  Read [docs/WRITING_LESSONS.md](docs/WRITING_LESSONS.md) and copy `paths/example_dice.py`.
- **Improve an existing step.** Clearer text, a better live view, a more surprising experiment.
- **Fix bugs** and **test on hardware**: tell us what works on a Pi 3/4/5, other boards, Windows, macOS.
- **Open an idea issue** with the "Lesson idea" template before starting something big, so nobody duplicates work.

## Development setup

```bash
git clone https://github.com/<you>/zerolab.git && cd zerolab
pip install numpy                       # the only dependency
python3 lab.py                          # run the app (make the terminal at least 100x30)
python3 -m unittest discover -s tests   # tests
python3 lab.py gradcheck                # verifies the transformer's hand-written gradients
```

## Rules for code

1. **Standard library + NumPy only.** No new dependencies. If a lesson needs a tool (tcpdump, dig), check for it
   and explain how to install it when it's missing; never crash.
2. **Fit the Pi Zero 2 W.** 512 MB RAM, 4 slow cores, maybe a 32-bit OS. Experiments should finish in seconds,
   and long ones must be generators that `yield` so the screen stays live and Esc can stop them.
   Use `np.intp` (not `int64`) for indexes, sizes and `np.repeat` counts, so 32-bit Pis don't crash.
3. **Cross-platform.** Guard Unix-only modules (`resource`, `termios`, `fork`) and show a friendly note on Windows.
4. **Servers bind to port 0** (let the OS choose) unless a fixed port is part of the lesson, and always shut down
   cleanly in `step.cleanup`.
5. **The code panel is part of the lesson.** Keep the functions you pass as `code=` short and readable;
   that source is what learners read.
6. Follow the style of the surrounding file. Lines up to about 120 characters.

## Rules for security lessons (non-negotiable)

- Every offensive technique targets **only the learner's own machine** or an in-memory lab you create. The port
  scanner must keep refusing other addresses, and there is a test for that.
- No real-world targets, no live credentials, no malware, no exploits for real software.
- Each attack lesson also teaches the defence.

Pull requests that break these rules will be closed.

## Rules for lesson text

- Short. One idea per step. A step's lesson should fit on a 100-column screen without scrolling.
- Concrete before abstract: show the result, then explain it.
- Be accurate. If you simplify, say so in a `hint` or note.

## Pull requests

1. Fork, then create a branch: `git checkout -b path-compilers`.
2. Make your change and run the tests and `gradcheck`.
3. Try your path end to end in the app: every step, every experiment, then Esc mid-experiment.
4. Open a pull request and fill in the template. CI runs on Python 3.10, 3.11 and 3.13.
5. Add a test in `tests/` for any new engine or for logic a lesson depends on.

Small PRs get reviewed fastest. By contributing you agree your work is released under the MIT License.
