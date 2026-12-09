import base64, io, json, os, sys, tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = {
    "encoder": {
        "slug": "vc-encoder",
        "title": "vc-encoder",
        "files": ["model.py", "f0.py", "train_encoder.py"],
        "datasets": ["justsahil/libritts-r"],
        "run": """
sh("pip install -q onnxruntime-gpu soundfile")
import onnxruntime as ort
print("ort providers", ort.get_available_providers(), flush=True)
assert "CUDAExecutionProvider" in ort.get_available_providers(), "no CUDA EP for onnxruntime"
fetch("https://huggingface.co/Scicom-intl/rmvpe-onnx/resolve/main/rmvpe.onnx", "/kaggle/code/models/rmvpe.onnx")
libri = find("train-clean-100", dirs=True)[0]
import glob
prev = sorted(glob.glob("/kaggle/input/**/enc_last.pt", recursive=True))
os.makedirs("/kaggle/working/out", exist_ok=True)
if prev:
    sh(f"cp {prev[0]} /kaggle/working/out/")
sh(f"cd /kaggle/code && python -u train_encoder.py {libri} /tmp/vcwork /kaggle/working/out --hours 10.5")
""",
    },
    "generator": {
        "slug": "vc-generator",
        "title": "vc-generator",
        "files": ["model.py", "f0.py", "prep.py", "train.py", "fetch_data.py"] + ['.work/candidates/hifi-tts_6097/astralplane_05_leadbeater_0111.wav', '.work/candidates/hifi-tts_6097/bambatse_02_haggard_0023.wav', '.work/candidates/hifi-tts_9017/celebratedcrimesv1_15_dumas_0125.wav', '.work/candidates/hifi-tts_9017/dartagnan03part1_001_dumas_0003.wav'],
        "kernels": ["fartingpoop/vc-encoder"],
        "datasets": ["fredrelec/hi-fi-tts-v0"],
        "run": """
import glob, json, shutil, time
T0 = time.time()
sh("pip install -q onnxruntime-gpu soundfile praat-parselmouth vocos pyarrow requests")
fetch("https://huggingface.co/Scicom-intl/rmvpe-onnx/resolve/main/rmvpe.onnx", "/kaggle/code/models/rmvpe.onnx")
fetch("https://huggingface.co/charactr/vocos-mel-24khz/resolve/main/pytorch_model.bin", "/kaggle/code/models/vocos_mel_24k.bin")
enc = sorted(glob.glob("/kaggle/input/**/encoder.pt", recursive=True))
print("encoder", enc, flush=True)
assert enc, "no encoder.pt in inputs"
data = "/kaggle/working/data"
prev = sorted(glob.glob("/kaggle/input/**/data/index.tsv", recursive=True))
if prev:
    data = os.path.dirname(prev[0])
elif not os.path.exists(data + "/index.tsv"):
    man = find("92_manifest_clean_train.json")
    if man:
        hifi = os.path.dirname(man[0])
        for spk, cfg in [("92", "clean"), ("8051", "other"), ("9136", "other"), ("11614", "other"), ("11697", "other"), ("12787", "other")]:
            out, tot = f"/tmp/src/hifi_{spk}", 0.0
            os.makedirs(out, exist_ok=True)
            for n, line in enumerate(open(f"{hifi}/{spk}_manifest_{cfg}_train.json")):
                r = json.loads(line)
                src = os.path.join(hifi, r["audio_filepath"])
                assert os.path.exists(src), src
                os.symlink(src, f"{out}/{n}{os.path.splitext(src)[1]}")
                tot += r["duration"]
                if tot > 6 * 3600:
                    break
            print("hifi", spk, f"{tot / 3600:.2f}h", flush=True)
        sh("cd /kaggle/code && python -u fetch_data.py /tmp/src --speakers ''")
    else:
        sh("cd /kaggle/code && python -u fetch_data.py /tmp/src --hours 6")
    sh(f"cd /kaggle/code && python -u prep.py /tmp/src {data} --workers 4")
    shutil.rmtree("/tmp/src", ignore_errors=True)
print(f"data ready {(time.time() - T0) / 60:.0f}min", flush=True)
os.makedirs("/kaggle/working/out", exist_ok=True)
last = sorted(glob.glob("/kaggle/input/**/out/last.pt", recursive=True))
if last and not os.path.exists("/kaggle/working/out/last.pt"):
    shutil.copy(last[0], "/kaggle/working/out/last.pt")
hours = 11.4 - (time.time() - T0) / 3600
ev = " ".join(glob.glob("/kaggle/code/.work/candidates/*/*.wav"))
sh(f"cd /kaggle/code && python -u train.py {data} /kaggle/working/out --encoder {enc[0]} --vocos models/vocos_mel_24k.bin --hours {hours:.2f} --workers 4 --eval {ev}")
""",
    },
    "encoder-smoke": {
        "slug": "vc-encoder-smoke",
        "title": "vc-encoder-smoke",
        "files": ["model.py", "f0.py", "train_encoder.py"],
        "datasets": ["justsahil/libritts-r"],
        "run": """
sh("pip install -q onnxruntime-gpu soundfile")
import onnxruntime as ort, time
print("ort providers", ort.get_available_providers(), flush=True)
assert "CUDAExecutionProvider" in ort.get_available_providers(), "no CUDA EP for onnxruntime"
fetch("https://huggingface.co/Scicom-intl/rmvpe-onnx/resolve/main/rmvpe.onnx", "/kaggle/code/models/rmvpe.onnx")
t = time.time()
libri = find("dev-clean", dirs=True)[0]
print("libri", libri, f"found in {time.time() - t:.0f}s", flush=True)
sh("df -h /tmp /kaggle/working | cat; nvidia-smi --query-gpu=name,memory.total --format=csv")
os.environ.update(VC_EVAL_EVERY="200", VC_KM_FILES="500")
sh(f"cd /kaggle/code && python -u train_encoder.py {libri} /tmp/vcwork /kaggle/working/out --steps 600 --hours 1.5")
""",
    },
}

PRELUDE = '''import base64, io, os, subprocess, tarfile, urllib.request
def sh(c):
    print("+", c, flush=True)
    subprocess.run(c, shell=True, check=True)
def fetch(url, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        urllib.request.urlretrieve(url, dst)
os.makedirs("/kaggle/code", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE))).extractall("/kaggle/code")
os.environ["PYTHONUNBUFFERED"] = "1"
def find(name, dirs=False, root="/kaggle/input", depth=6):
    hits, level = [], [root]
    for _ in range(depth):
        nxt = []
        for d in level:
            try:
                ents = list(os.scandir(d))
            except OSError:
                continue
            for e in ents:
                if e.name == name and e.is_dir() == dirs:
                    hits.append(e.path)
                elif e.is_dir() and len(ents) < 300:
                    nxt.append(e.path)
        if hits:
            return sorted(hits)
        level = nxt
    print("not found:", name, "inputs:", os.listdir(root), flush=True)
    return []
'''


def build(job, user):
    j = JOBS[job]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for f in j["files"]:
            t.add(os.path.join(ROOT, f), arcname=f)
    out = os.path.join(ROOT, ".work", "kaggle", job)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "run.py"), "w") as f:
        f.write(f"CODE = {base64.b64encode(buf.getvalue()).decode()!r}\n" + PRELUDE + j["run"])
    meta = {"id": f"{user}/{j['slug']}", "title": j["title"], "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": j.get("datasets", []), "competition_sources": [], "kernel_sources": j.get("kernels", [])}
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(out)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
