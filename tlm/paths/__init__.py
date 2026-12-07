"""All built-in learning paths, plus any lesson files dropped into the paths/ folder."""
import importlib
import os

from .. import data
from ..learn import PATHS, load_plugins, register

BUILTIN = ["ai", "ml", "net", "sec", "sys", "devops", "ship", "chain", "game", "vec"]
ERRORS = []


def load_all():
    PATHS.clear()
    from .. import journey
    register(journey.PATH)
    for name in BUILTIN[1:]:
        try:
            mod = importlib.import_module(f".{name}", __name__)
            register(mod.PATH)
        except ModuleNotFoundError as e:
            if e.name and e.name.endswith(name):
                continue
            ERRORS.append(f"{name}: {e}")
        except Exception as e:
            ERRORS.append(f"{name}: {type(e).__name__}: {e}")
    ERRORS.extend(load_plugins(os.path.join(data.ROOT, "paths")))
    return PATHS
