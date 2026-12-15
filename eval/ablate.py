import sys, glob, logging
from pathlib import Path
import numpy as np, librosa, soundfile as sf, torch
logging.disable(logging.WARNING)
sys.path.insert(0, str(Path.home() / "vc/cosyvoice3"))
from cv3_live import Engine, Stream, TOK, LOOK
OUT = Path.home() / "vc/cosyvoice3/out"
e = Engine(); e.set_target(str(Path.home() / "vc/seedvc/in/ref/hifi-tts_92/scarletletter_10_hawthorne_0419.wav"), 3.0)
mels = []
fm = e.flow_mel
def rec(*a):
    m = fm(*a); mels.append(m); return m
e.flow_mel = rec
def voc_full(m):
    with torch.inference_mode():
        return e.hift.inference(speech_feat=m[None], finalize=True)[0][0].cpu().numpy()
def voc_win(m, hop=24, ctx=40):
    out, done = [], 0
    with torch.inference_mode():
        for end in range(hop, m.shape[1] + hop, hop):
            s = max(0, done - ctx)
            w, _ = e.hift.inference(speech_feat=m[None, :, s:end], finalize=False)
            w = w[0, (done - s) * 480:]
            done += w.shape[0] // 480
            out.append(w.cpu().numpy())
    return np.concatenate(out)
def save(tag, src, y):
    o = OUT / f"live_abl_{tag}" / Path(src).parent.name / Path(src).name
    o.parent.mkdir(parents=True, exist_ok=True); sf.write(o, y, 24000)
for src in sorted(glob.glob(str(Path.home() / "vc/seedvc/in/src/*/*.wav"))):
    x = np.concatenate([librosa.load(src, sr=16000)[0], np.zeros(16000, np.float32)])
    mels.clear()
    st = Stream(e, 12, 25, 4, 4.0, 4, cfg=0)
    y = np.concatenate([st.push(x[i:i + 7680]) for i in range(0, len(x), 7680)])
    save("win", src, y)
    save("fullvoc", src, voc_full(torch.cat(mels, 1)))
    with torch.inference_mode():
        t = e.tokenize(x)
        z = torch.zeros(0, dtype=torch.int32, device=e.dev)
        moff = fm(z, torch.zeros(80, 0, device=e.dev), torch.cat([t, t[-1:].repeat(LOOK)]), 4, 0)
        moff10 = fm(z, torch.zeros(80, 0, device=e.dev), torch.cat([t, t[-1:].repeat(LOOK)]), 10, 0.7)
    save("off", src, voc_full(moff))
    save("offwinvoc", src, voc_win(moff))
    save("off10", src, voc_full(moff10))
    print("done", src, flush=True)
