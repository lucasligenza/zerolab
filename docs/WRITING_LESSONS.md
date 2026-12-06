# Writing a lesson

A lesson is a plain Python file. Put it in `paths/` and it shows up on the home screen as a new path.
No registration and no build step. `paths/example_dice.py` is a complete working example (about 40 lines).

## The three pieces

```
Path     a topic, shown as a card on the home screen
Chapter  one sitting, about 5 minutes, with a progress bar
Step     one idea: a lesson, live results, the real code, and maybe an experiment
```

```python
from tlm.learn import Chapter, Path, R, Step
from tlm.ui import C

def my_chapter(app):                    # called when the chapter opens
    ctx = {}                            # state shared by this chapter's steps

    def run():                          # Enter runs this. A generator updates
        for i in range(100):            # ctx and yields; the screen redraws
            ctx["i"] = i                # between yields, so long experiments
            yield                       # stay live (and can be stopped).

    def view():                         # rebuilt every frame: keep it cheap
        return R().text("What this shows.").kv("progress", ctx.get("i", 0))

    return [Step("Title (try it!)", "One-line lesson.", code=run, marks=("ctx[",),
                 view=view, act=run, label="what Enter does")]

PATH = Path("mine", "My topic", "◆", C["cyan"], "one-line pitch",
            [Chapter("one", "First chapter", "tagline", C["cyan"], my_chapter, n=1)])
```

## `Step` options

| option | what it does |
|-|-|
| `code=fn, marks=("text",)` | shows `fn`'s source on the right, lighting up lines containing any mark |
| `view=fn` | returns an `R` result for the live panel |
| `act=fn` | Enter runs it. Return a generator for anything that takes time. |
| `label="…"` | the hint shown for Enter |
| `inp=TextInput("default")` | a text box above the live panel. Read `.value` in your view. |
| `keys=fn` | `fn(key)` returns True if it handled the key (for games and toggles) |
| `hint=[("key", "what")]` | extra key hints in the bottom bar |

## `R`: building the live panel

Chain the calls: `R().text(…).kv(…).bar(…)`

| call | draws |
|-|-|
| `.text(s, color)` `.note(s)` `.good(s)` `.warn(s)` `.bad(s)` | wrapped text |
| `.title(s)` | a bold line |
| `.kv(label, value, color)` | a label/value row |
| `.bar(label, fraction, right_text, colors)` | a smooth gradient bar |
| `.chart([(values, color), …], height)` | a braille line chart |
| `.table(headers, rows, widths)` | a table. A cell can be `(text, color)`. |
| `.tokens(list)` | coloured chips |
| `.hex(bytes, spans, palette)` | a hex dump |
| `.strip(label, values)` | a heat-map strip |
| `.code(text)` | monospace lines |
| `.lines([[(text, color), …], …])` | raw coloured lines, for game boards and diagrams |
| `.gap()` | a blank line |

Colors: `"text" "sub" "dim" "good" "warn" "bad" "cyan" "magenta" "purple" "orange" "blue" "pink" "yellow"
"red" "green"`, or any `(r, g, b)` tuple.

## Make it good

- **One idea per step.** If the lesson needs more than 3 sentences, split the step.
- **Show real data.** Compute on the learner's own machine and text, not canned numbers.
- **Put the teaching code in the lesson file**, so the code panel shows exactly what ran.
- **Size it for a Pi Zero 2 W:** 512 MB RAM, 4 slow cores, and maybe a 32-bit OS. Keep arrays under ~30 MB. Make anything over ~1 s a generator.
- **Security lessons must target only the learner's own machine.** See `tlm/paths/sec.py`: its scanner refuses other hosts.

Run `python3 -m unittest discover -s tests` before you share. Your lesson file is checked the next time the lab starts, and any error appears as a red message there.
