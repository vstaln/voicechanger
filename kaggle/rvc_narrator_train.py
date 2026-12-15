import os, re, signal, subprocess, time, zipfile
from pathlib import Path

START = time.time()
TRAIN_DEADLINE = 10 * 3600
FT_SRC = sorted(Path("/kaggle/input").rglob("narrator_*e_*s.pth"), key=lambda f: int(re.search(r"_(\d+)e_", f.name).group(1))) if Path("/kaggle/input").exists() else []
NAME = "narrator_nv" if FT_SRC else "narrator"
EPOCHS, SAVE_EVERY = (60, 10) if FT_SRC else (200, 20)
W = Path("/kaggle/working")
OUT = W / "out"
OUT.mkdir(parents=True, exist_ok=True)
T = Path("/tmp/rvc")
T.mkdir(parents=True, exist_ok=True)
A, D, PY = T / "applio", T / "dataset", f"{T}/venv/bin/python"
GPUS = "-".join(str(i) for i in range(len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines())))
D.mkdir(exist_ok=True)
LOG = open(OUT / "train_log.txt", "a", buffering=1)
ENV = dict(os.environ, APPLIO_LOGS_DIR=str(T / "logs"), PYTHONUNBUFFERED="1")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(f"[{(time.time() - START) / 60:7.1f} min] {s}\n")


def sh(cmd):
    log("$", cmd)
    p = subprocess.run(cmd, shell=True, env=ENV, capture_output=True, text=True)
    for line in (p.stdout + p.stderr).splitlines()[-40:]:
        log("  |", line)
    if p.returncode:
        raise SystemExit(f"command failed ({p.returncode}): {cmd}")
    return p.stdout


MERGE = """
import sys, torch
sys.path.insert(0, ".")
from rvc.lib.tools.prerequisites_download import ensure_pretrained
pg, pd = ensure_pretrained("HiFi-GAN", 40000)
base = torch.load(pg, map_location="cpu", weights_only=True)
ours = torch.load(sys.argv[1], map_location="cpu", weights_only=True)["weight"]
m = base["model"]
hit = [k for k, v in ours.items() if k in m and m[k].shape == v.shape]
for k in hit:
    m[k] = ours[k].float()
print("replaced", len(hit), "of", len(m), "tensors; from base:", sum(k not in hit for k in m))
if len(hit) != len(ours):
    raise SystemExit("tensor mismatch between source model and base")
torch.save(base, sys.argv[2])
open(sys.argv[3], "w").write(pd)
"""


def duration(p):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)]).decode())


sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; ffmpeg -version | head -n 1; python --version")
sh("pip install -q uv")
sh(f"git clone -q https://github.com/IAHispano/Applio {A} && cd {A} && git checkout -q 804d930 && git log -1 --format='%h %cd'")
sh(f"uv venv -q {T}/venv --python 3.12")
sh(f"cd {A} && UV_HTTP_TIMEOUT=300 uv pip install -q --python {PY} -r requirements-engine.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match")
sh(f"{PY} -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))'")

speech = 0.0
for path, limit in [("scarletletterver2_1501_librivox/scarletletter_10_hawthorne_128kb.mp3", None), ("beyondgoodandevil_1910_librivox/beyondgoodandevil_07_nietzsche_128kb.mp3", 35 * 60)]:
    mp3 = T / Path(path).name
    sh(f"curl -sSL --retry 5 -o {mp3} https://archive.org/download/{path}")
    total = duration(mp3)
    end = total - 25 if limit is None else min(total - 25, 25 + limit)
    sh(f"ffmpeg -nostdin -loglevel error -y -ss 25 -to {end:.2f} -i {mp3} -ac 1 -ar 40000 {D}/speech_{mp3.stem}.wav")
    speech += end - 25
    mp3.unlink()

z = T / "CSD.zip"
sh(f"curl -sSL --retry 5 -o {z} https://zenodo.org/records/4785016/files/CSD.zip")
with zipfile.ZipFile(z) as f:
    names = f.namelist()
    log("CSD zip entries:", len(names))
    for n in names[:30]:
        log("  ", n)
    wavs = sorted(n for n in names if n.lower().endswith(".wav") and "english" in n.lower())
    log("English wavs:", len(wavs))
    if not wavs:
        raise SystemExit("no English wavs found in CSD.zip")
    f.extractall(T / "csd", members=wavs)
z.unlink()
picked, singing = [], 0.0
for n in wavs:
    if singing >= 20 * 60:
        break
    p = T / "csd" / n
    picked.append(p)
    singing += duration(p)
(T / "concat.txt").write_text("".join(f"file '{p}'\n" for p in picked))
sh(f"ffmpeg -nostdin -loglevel error -y -f concat -safe 0 -i {T}/concat.txt -ac 1 -ar 40000 {D}/singing_csd_english.wav")


def pick_quality(files, budget):
    import numpy as np, soundfile as sf
    scored = []
    for f in files:
        try:
            x, sr = sf.read(f, dtype="float32", always_2d=True)
        except Exception:
            continue
        x = x.mean(1)
        if sr < 44100 or len(x) < sr // 2 or (np.abs(x) > 0.99).mean() > 0.001:
            continue
        n = len(x) // 1024
        r = np.sqrt((x[: n * 1024].reshape(n, 1024) ** 2).mean(1)) + 1e-9
        scored.append((20 * np.log10(np.percentile(r, 95) / np.percentile(r, 10)), len(x) / sr, f))
    scored.sort(reverse=True)
    out, total = [], 0.0
    for q, d, f in scored:
        if total >= budget or q < 20:
            break
        out.append(f)
        total += d
    return out, total


def concat_40k(files, dst):
    import numpy as np, soundfile as sf, librosa
    parts = []
    for f in files:
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        x = librosa.resample(x.mean(1), orig_sr=sr, target_sr=40000)
        parts += [x / max(1e-6, np.abs(x).max()) * 0.8, np.zeros(12000, np.float32)]
    sf.write(dst, np.concatenate(parts), 40000, subtype="PCM_16")


extra = ""
try:
    sh("pip install -q soundfile librosa")
    z = T / "vocalsound.zip"
    sh(f"curl -sSL --retry 5 -o {z} 'https://www.dropbox.com/s/ybgaprezl8ubcce/vs_release_44k.zip?dl=1'")
    budgets = {"laughter": 240, "sigh": 120, "cough": 90, "throatclearing": 60, "sneeze": 45, "sniff": 45}
    with zipfile.ZipFile(z) as f:
        names = [n for n in f.namelist() if re.search(r"(^|/)f\d+_\d+_([a-z]+)\.wav$", n)]
        if any("44k" in n for n in names):
            names = [n for n in names if "44k" in n]
        log("VocalSound female clips:", len(names))
        f.extractall(T / "vs", members=names)
    z.unlink()
    for cls, budget in budgets.items():
        files = sorted(T / "vs" / n for n in names if n.endswith(f"_{cls}.wav"))
        chosen, secs = pick_quality(files, budget)
        if chosen:
            concat_40k(chosen, D / f"nonverbal_vs_{cls}.wav")
        extra += f"vocalsound_{cls}: {len(chosen)} of {len(files)} clips, {secs / 60:.1f} min\n"
except BaseException as e:
    extra += f"vocalsound failed: {e!r}\n"
log(extra)

try:
    sh("pip install -q pyarrow soundfile librosa")
    import io, numpy as np, soundfile as sf, librosa, pyarrow.parquet as pq
    ex = T / "expresso"
    ex.mkdir(exist_ok=True)
    keep = {}
    for i in range(12):
        pf = T / "expresso.parquet"
        sh(f"curl -sSL --retry 5 -o {pf} https://huggingface.co/datasets/ylacombe/expresso/resolve/main/read/train-{i:05d}-of-00012.parquet")
        t = pq.read_table(pf, columns=["audio", "speaker_id", "style"])
        for a, spk, sty in zip(t["audio"].to_pylist(), t["speaker_id"].to_pylist(), t["style"].to_pylist()):
            sty = "whisper" if "whisper" in sty else "laughing" if "laugh" in sty else sty
            k = (spk, sty)
            if sty in ("whisper", "laughing") or (sty == "default" and len(keep.get(k, [])) < 4):
                dst = ex / f"{spk}_{sty}_{len(keep.get(k, []))}.wav"
                x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
                sf.write(dst, x.mean(1), sr, subtype="PCM_16")
                keep.setdefault(k, []).append(dst)
        pf.unlink()
    female = []
    for spk in sorted({s for s, _ in keep}):
        f0s = []
        for f in keep.get((spk, "default"), []):
            y, sr = librosa.load(f, sr=16000, duration=20)
            f0 = librosa.yin(y, fmin=60, fmax=400, sr=16000)
            f0s.append(np.median(f0[(f0 > 60) & (f0 < 400)]))
        med = float(np.median(f0s)) if f0s else 0.0
        extra += f"expresso {spk}: median f0 {med:.0f} Hz\n"
        if med > 165:
            female.append(spk)
    for sty in ("whisper", "laughing"):
        chosen, secs = [], 0.0
        for spk in female:
            files, s2 = pick_quality(keep.get((spk, sty), []), 180)
            chosen += files
            secs += s2
        if chosen:
            concat_40k(chosen, D / f"expressive_expresso_{sty}.wav")
        extra += f"expresso_{sty}: speakers {female}, {len(chosen)} clips, {secs / 60:.1f} min\n"
except BaseException as e:
    extra += f"expresso failed: {e!r}\n"
log(extra)
summary = f"speech_min={speech / 60:.1f}\nsinging_min={singing / 60:.1f}\nsinging_files={len(picked)}\n" + "".join(f"  {p.name}\n" for p in picked) + extra
(OUT / "data_summary.txt").write_text(summary)
log(summary)

sh(f"cd {A} && {PY} core.py prerequisites --no-pretraineds-hifigan --models --no-exe")
sh(f"cd {A} && {PY} core.py preprocess --model-name {NAME} --dataset-path {D} --sample-rate 40000 --cpu-cores 4")
sh(f"cd {A} && {PY} core.py extract --model-name {NAME} --f0-method rmvpe --gpu {GPUS} --sample-rate 40000 --cpu-cores 4 --embedder-model contentvec")

ft = ""
if FT_SRC:
    log("continuing from", FT_SRC[-1])
    (T / "merge.py").write_text(MERGE)
    sh(f"cd {A} && {PY} {T}/merge.py {FT_SRC[-1]} {T}/ft_G.pth {T}/ft_D.txt")
    ft = f" --custom-pretrained --g-pretrained-path {T}/ft_G.pth --d-pretrained-path {(T / 'ft_D.txt').read_text()}"
cmd = f"cd {A} && exec {PY} core.py train --model-name {NAME} --save-every-epoch {SAVE_EVERY} --total-epoch {EPOCHS} --sample-rate 40000 --batch-size 8 --gpu {GPUS} --index-algorithm Auto --save-only-latest" + ft
log("$", cmd)
p = subprocess.Popen(cmd, shell=True, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
stopped = False
first_epoch_t = None
for line in p.stdout:
    line = line.rstrip()
    m = re.search(r"epoch[=: ]+(\d+)", line, re.I)
    if m and int(m.group(1)) >= 1:
        e = int(m.group(1))
        if first_epoch_t is None:
            first_epoch_t = (e, time.time())
        elif e > first_epoch_t[0]:
            per = (time.time() - first_epoch_t[1]) / (e - first_epoch_t[0])
            line += f"  [{per:.1f}s/epoch, projected end of training at {(time.time() - START + per * (EPOCHS - e)) / 3600:.2f} h]"
    log(line)
    if not stopped and time.time() - START > TRAIN_DEADLINE:
        log("deadline reached, stopping training; the last saved epoch is kept")
        os.killpg(p.pid, signal.SIGTERM)
        stopped = True
p.wait()
log("train exit code", p.returncode)
exp = T / "logs" / NAME
if stopped or not list(exp.glob("*.index")):
    sh(f"cd {A} && {PY} core.py index --model-name {NAME} --index-algorithm Auto")
for f in sorted(exp.glob(f"{NAME}_*e_*s.pth")) + sorted(exp.glob("*.index")) + sorted(exp.glob("[GD]_*.pth")):
    (OUT / f.name).write_bytes(f.read_bytes())
for f in sorted(OUT.iterdir()):
    log(f"{f.name} {f.stat().st_size / 1e6:.1f} MB")
log("done")
