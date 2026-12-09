import argparse, glob, json, os, random
from multiprocessing import Pool
import numpy as np
import soundfile as sf
import parselmouth
from parselmouth.praat import call
import torch, torchaudio
from model import SR, n_frames, f0_to_frames

MIN_SEC = 1.0
EXTS = ("wav", "flac", "mp3", "ogg")


def load(path):
    x, r = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(1))
    return (torchaudio.functional.resample(x, r, SR) if r != SR else x).numpy()


def trim(x, thr_db=-40):
    hop = SR // 100
    e = np.sqrt(np.convolve(x ** 2, np.ones(hop) / hop, "valid")[::hop] + 1e-12)
    on = np.where(20 * np.log10(e / e.max()) > thr_db)[0]
    if len(on) == 0:
        return x[:0]
    return x[max(0, (on[0] - 5) * hop): (on[-1] + 5) * hop]


def perturb(x, rng):
    peak = np.abs(x).max()
    if peak < 1e-4:
        return x.copy()
    fr = rng.uniform(0.72, 0.95) if rng.random() < 0.75 else rng.uniform(0.95, 1.1)
    try:
        s = parselmouth.Sound(x.astype(np.float64), SR)
        y = call(s, "Change gender", 75, 600, fr, rng.uniform(80, 200), rng.uniform(0.7, 1.3), 1.0).values[0]
    except Exception:
        return x.copy()
    y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)].astype(np.float32)
    return y / (np.abs(y).max() + 1e-8) * peak


def job(args):
    i, path, spk, out = args
    try:
        x = trim(load(path))
    except Exception as e:
        print("skip", path, e, flush=True)
        return None
    if len(x) < MIN_SEC * SR:
        return None
    x = np.clip(x / (np.sqrt(np.mean(x ** 2)) + 1e-8) * 0.1, -1, 1)
    np.save(f"{out}/clean/{i}.npy", (x * 32767).astype(np.int16))
    return i, len(x), spk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    for d in ("clean", "f0"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    names = sorted(d for d in os.listdir(a.src) if os.path.isdir(f"{a.src}/{d}") and not d.startswith(("_", ".")))
    tasks = []
    for s, name in enumerate(names):
        files = sorted(f for e in EXTS for f in glob.glob(f"{a.src}/{name}/**/*.{e}", recursive=True))
        tasks += [(len(tasks) + k, f, s, a.out) for k, f in enumerate(files)]
        print(name, len(files), "files", flush=True)
    with Pool(a.workers) as p:
        done = sorted(r for r in p.imap_unordered(job, tasks, chunksize=8) if r)
    from f0 import F0Tracker
    tr = F0Tracker()
    logf = [[] for _ in names]
    for k, (i, n, s) in enumerate(done):
        x = torch.from_numpy(np.load(f"{a.out}/clean/{i}.npy").astype(np.float32) / 32767)
        f0, _ = tr(torchaudio.functional.resample(x, SR, 16000).numpy())
        f = f0_to_frames(f0, n_frames(n)).numpy()
        np.save(f"{a.out}/f0/{i}.npy", f)
        logf[s].append(np.log(f[f > 0]))
        if k % 1000 == 0:
            print("f0", k, "/", len(done), flush=True)
    spk = []
    for s, name in enumerate(names):
        l = np.concatenate(logf[s]) if logf[s] else np.zeros(1)
        n = sum(n for _, n, t in done if t == s)
        spk.append({"name": name, "clips": sum(1 for *_, t in done if t == s), "hours": n / SR / 3600,
                    "mu": float(l.mean()), "sd": float(l.std()), "lo": float(np.exp(np.percentile(l, 2))), "hi": float(np.exp(np.percentile(l, 98)))})
        print(spk[-1], flush=True)
    json.dump(spk, open(f"{a.out}/speakers.json", "w"), indent=1)
    with open(f"{a.out}/index.tsv", "w") as f:
        f.writelines(f"{i}\t{n}\t{s}\n" for i, n, s in done)
    print(len(done), "clips,", sum(n for _, n, _ in done) / SR / 3600, "hours", flush=True)


if __name__ == "__main__":
    main()
