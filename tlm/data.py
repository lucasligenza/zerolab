"""tlm.data - where text comes from and where models go. Reuses TinyLM's focuses."""
import contextlib
import io
import os

import tinylm as _t

ROOT, MODELS, DATA = _t.ROOT, _t.MODELS, _t.DATA
NOTES = os.path.join(DATA, "notes")
_cache = {}


def focuses():
    return _t.all_focuses()


def text_for(name):
    """Full text for a focus (downloads presets the first time, quietly)."""
    if name in _cache:
        return _cache[name]
    cfg = focuses().get(name)
    if cfg is None:
        raise KeyError(f"unknown focus '{name}'")
    with contextlib.redirect_stdout(io.StringIO()):
        text = _t.load_focus_text(name, cfg)
    _cache[name] = text
    return text


def split(text):
    """Same 90/10 split for every model, so their scores are comparable."""
    n = int(len(text) * 0.9)
    return text[:n], text[n:]


def path(kind, focus, ext):
    os.makedirs(MODELS, exist_ok=True)
    return os.path.join(MODELS, f"{kind}_{focus}.{ext}")


def exists(kind, focus, ext):
    return os.path.exists(os.path.join(MODELS, f"{kind}_{focus}.{ext}"))


def char_model_exists(focus):
    return os.path.exists(os.path.join(MODELS, f"{focus}.npz"))
