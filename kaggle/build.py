import base64, io, json, os, sys, tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = {
    "encoder": {
        "slug": "vc-encoder",
        "title": "vc-encoder",
        "files": ["model.py", "f0.py", "train_encoder.py"],
        "run": """
sh("pip install -q onnxruntime-gpu soundfile")
import onnxruntime as ort
print("ort providers", ort.get_available_providers(), flush=True)
assert "CUDAExecutionProvider" in ort.get_available_providers(), "no CUDA EP for onnxruntime"
fetch("https://huggingface.co/Scicom-intl/rmvpe-onnx/resolve/main/rmvpe.onnx", "/kaggle/code/models/rmvpe.onnx")
if not os.path.exists("/tmp/libri/done"):
    sh("mkdir -p /tmp/libri && curl -sL https://www.openslr.org/resources/141/train_clean_100.tar.gz | tar -xz -C /tmp/libri && touch /tmp/libri/done")
import glob
prev = sorted(glob.glob("/kaggle/input/**/enc_last.pt", recursive=True))
os.makedirs("/kaggle/working/out", exist_ok=True)
if prev:
    sh(f"cp {prev[0]} /kaggle/working/out/")
sh("cd /kaggle/code && python -u train_encoder.py /tmp/libri /tmp/vcwork /kaggle/working/out --hours 10.5")
""",
    },
    "generator": {
        "slug": "vc-generator",
        "title": "vc-generator",
        "files": ["model.py", "f0.py", "prep.py", "train.py", "fetch_data.py"] + ['.work/candidates/hifi-tts_6097/astralplane_05_leadbeater_0111.wav', '.work/candidates/hifi-tts_6097/bambatse_02_haggard_0023.wav', '.work/candidates/hifi-tts_9017/celebratedcrimesv1_15_dumas_0125.wav', '.work/candidates/hifi-tts_9017/dartagnan03part1_001_dumas_0003.wav'],
        "kernels": ["fartingpoop/vc-encoder"],
        "run": """
import glob, shutil, time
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
        "run": """
sh("pip install -q onnxruntime-gpu soundfile")
import onnxruntime as ort, time
print("ort providers", ort.get_available_providers(), flush=True)
assert "CUDAExecutionProvider" in ort.get_available_providers(), "no CUDA EP for onnxruntime"
fetch("https://huggingface.co/Scicom-intl/rmvpe-onnx/resolve/main/rmvpe.onnx", "/kaggle/code/models/rmvpe.onnx")
t = time.time()
sh("mkdir -p /tmp/libri && curl -sL https://www.openslr.org/resources/141/dev_clean.tar.gz | tar -xz -C /tmp/libri")
print(f"download+extract {time.time() - t:.0f}s", flush=True)
sh("df -h /tmp /kaggle/working | cat; nvidia-smi --query-gpu=name,memory.total --format=csv")
os.environ.update(VC_EVAL_EVERY="200", VC_KM_FILES="500")
sh("cd /kaggle/code && python -u train_encoder.py /tmp/libri /tmp/vcwork /kaggle/working/out --steps 600 --hours 1.5")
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
