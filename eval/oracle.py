import sys, glob, logging
from pathlib import Path
import numpy as np, librosa
sys.path.insert(0, str(Path.home() / "vc/cosyvoice3"))
import cv3_live
from cv3_live import Engine, Stream, TOK
full = {}
orig = Engine.tokenize
cur = {}
def tok(self, a):
    st = cur["st"]
    off = (a.__array_interface__["data"][0] - st.audio.__array_interface__["data"][0]) // 4 + st.base
    k = off // TOK
    return full["t"][k:k + len(a) // TOK]
_init = Stream.__init__
def init(self, *a, **k):
    _init(self, *a, **k); cur["st"] = self
Stream.__init__ = init
_load = librosa.load
def load(p, sr):
    y, s = _load(p, sr=sr)
    if "/src/" in p and sr == 16000:
        x = np.concatenate([y, np.zeros(16000, np.float32)])
        full["t"] = orig(cur["eng"], np.concatenate([np.zeros(TOK * 24, np.float32), x]))
    return y, s
cv3_live.librosa.load = load
_set = Engine.set_target
def st(self, *a):
    cur["eng"] = self; _set(self, *a); Engine.tokenize = tok
Engine.set_target = st
cv3_live.main()
