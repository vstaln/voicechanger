import argparse, glob, os, random
from multiprocessing import Pool
import numpy as np
import soundfile as sf
import parselmouth
from parselmouth.praat import call
import torch, torchaudio
from model import SR, SR_IN, n_frames, f0_to_frames

K = 4
MIN_SEC = 2.0


def load(path, sr):
    x, r = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(1))
    return torchaudio.functional.resample(x, r, sr).numpy() if r != sr else x.numpy()


def trim(x, sr, thr_db=-40):
    hop = sr // 100
    e = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2) + 1e-12) for i in range(0, len(x), hop)])
    on = np.where(20 * np.log10(e / e.max()) > thr_db)[0]
    if len(on) == 0:
        return x[:0]
    return x[max(0, (on[0] - 5) * hop): (on[-1] + 5) * hop]


def perturb(x16, rng):
    s = parselmouth.Sound(x16.astype(np.float64), SR_IN)
    fr = rng.uniform(1.05, 1.4) if rng.random() < 0.7 else rng.uniform(0.85, 1.05)
    y = call(s, "Change gender", 75, 600, fr, rng.uniform(90, 330), rng.uniform(0.8, 1.3), 1.0).values[0]
    y = np.pad(y, (0, max(0, len(x16) - len(y))))[: len(x16)]
    return y.astype(np.float32)


def job(args):
    i, path, out = args
    x = trim(load(path, SR), SR)
    if len(x) < MIN_SEC * SR:
        return None
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-8) * 0.1
    x = np.clip(x, -1, 1)
    np.save(f"{out}/clean/{i}.npy", (x * 32767).astype(np.int16))
    x16 = torchaudio.functional.resample(torch.from_numpy(x), SR, SR_IN).numpy()
    np.save(f"{out}/pert/{i}_0.npy", (x16 * 32767).astype(np.int16))
    rng = random.Random(i)
    for k in range(1, K):
        y = perturb(x16, rng)
        y = y / (np.abs(y).max() + 1e-8) * min(0.99, np.abs(x16).max() * 1.2)
        np.save(f"{out}/pert/{i}_{k}.npy", (y * 32767).astype(np.int16))
    return i, len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    for d in ("clean", "pert", "f0"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    files = sorted(f for e in ("wav", "flac", "mp3", "ogg") for f in glob.glob(f"{a.src}/**/*.{e}", recursive=True))
    print(len(files), "source files", flush=True)
    with Pool(a.workers) as p:
        done = [r for r in p.imap_unordered(job, [(i, f, a.out) for i, f in enumerate(files)], chunksize=4) if r]
    from f0 import F0Tracker
    tr = F0Tracker()
    for i, n in done:
        x16 = np.load(f"{a.out}/pert/{i}_0.npy").astype(np.float32) / 32767
        f0, _ = tr(x16)
        np.save(f"{a.out}/f0/{i}.npy", f0_to_frames(f0, n_frames(n)).numpy())
    with open(f"{a.out}/index.tsv", "w") as f:
        for i, n in sorted(done):
            f.write(f"{i}\t{n}\n")
    print(len(done), "clips,", sum(n for _, n in done) / SR / 3600, "hours", flush=True)


if __name__ == "__main__":
    main()
