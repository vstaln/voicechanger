import csv, glob, sys
from pathlib import Path
import numpy as np, librosa, onnxruntime as ort, torch, torchaudio.compliance.kaldi as kaldi, whisper
from torchaudio.functional import edit_distance

V = Path.home() / "vc"
SRC = V / "seedvc/in/src"
REFS = [V / "seedvc/in/ref/hifi-tts_92/beyondgoodandevil_07_nietzsche_0180.wav", V / "seedvc/in/ref/hifi-tts_92/secretagent_05_conrad_0442.wav"]
SYSTEMS = {
    "source": SRC,
    "llvc_offline": V / "eval/sys/llvc_offline",
    "llvc_stream_n1": V / "eval/sys/llvc_stream_n1",
    "meanvc2_120ms": V / "eval/sys/meanvc2_120ms",
    "meanvc2_40ms": V / "eval/sys/meanvc2_40ms",
    "sva_offline": V / "streamvoiceanon/out/offline_a10",
    "sva_stream": V / "streamvoiceanon/out/stream_a10",
    "cv3_offline": V / "cosyvoice3/out/offline_fp32",
    "cv3_stream": V / "cosyvoice3/out/stream_fp32",
    "psola": V / "eval/sys/psola",
}

SYSTEMS.update({d.name.replace("live_", "cv3_live_"): d for d in sorted((V / "cosyvoice3/out").glob("live_*"))})
only = set(sys.argv[2:])
if only:
    SYSTEMS = {k: v for k, v in SYSTEMS.items() if k in only}

cam = ort.InferenceSession(str(V / "cosyvoice3/model/campplus.onnx"), providers=["CPUExecutionProvider"])
asr = whisper.load_model("small.en", device="cuda")

def load(p):
    return librosa.load(str(p), sr=16000)[0]

def emb(y):
    f = kaldi.fbank(torch.from_numpy(y)[None], num_mel_bins=80, dither=0, sample_frequency=16000)
    f = f - f.mean(0, keepdim=True)
    e = cam.run(None, {cam.get_inputs()[0].name: f[None].numpy()})[0].flatten()
    return e / np.linalg.norm(e)

def f0(y):
    p, v, _ = librosa.pyin(y, fmin=60, fmax=500, sr=16000, frame_length=1024)
    p = p[v & ~np.isnan(p)]
    return float(np.median(p)) if p.size else float("nan")

def norm(t):
    return "".join(c for c in t.lower() if c.isalnum() or c == " ").split()

def text(y):
    return asr.transcribe(y, language="en", fp16=False)["text"]

ref_e = np.mean([emb(load(r)) for r in REFS], 0)
ref_e /= np.linalg.norm(ref_e)
src = {}
for p in sorted(SRC.glob("*/*.wav")):
    y = load(p)
    src[f"{p.parent.name}/{p.name}"] = (emb(y), norm(text(y)))

out = Path(sys.argv[1])
with out.open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["system", "clip", "f0_median_hz", "sim_target", "sim_source", "wer"])
    for name, root in SYSTEMS.items():
        for key, (se, words) in src.items():
            p = root / key
            if not p.exists():
                continue
            y = load(p)
            e = emb(y)
            hyp = norm(text(y))
            wer = edit_distance(words, hyp) / max(len(words), 1)
            w.writerow([name, key, f"{f0(y):.1f}", f"{e @ ref_e:.3f}", f"{e @ se:.3f}", f"{wer:.3f}"])
            fh.flush()
            print(name, key, flush=True)
