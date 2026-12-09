import argparse
import collections
import concurrent.futures
import hashlib
import io
import os
import shutil
import threading
import time
import zipfile

import pyarrow.parquet as pq
import requests

HF_BASE = "https://huggingface.co/datasets/MikhailT/hifi-tts/resolve/main/data/"
VOCALSET_URL = "https://zenodo.org/api/records/1442513/files/VocalSet11.zip/content"
VOCALSET_SIZE = 2077243579
VOCALSET_MD5 = "0c09396242f946e7111ad7d8fc649b81"
VOCALSET_SINGERS = range(1, 10)
AUDIO_EXT = {b"fLaC": ".flac", b"RIFF": ".wav"}
TRIES = 8
TIMEOUT = (20, 120)
RETRY_STATUS = {429, 500, 502, 503, 504}
TRANSIENT = (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError)
LOCAL = threading.local()

SHARDS = {
    "hifi_92": [
        ("train.clean-00025-of-00035-2c903be8f5a1cf84.parquet", 8, 35),
        ("train.clean-00026-of-00035-130a04ae3534d3ad.parquet", 0, 35),
        ("train.clean-00027-of-00035-282f0c11cbf80537.parquet", 0, 35),
        ("train.clean-00028-of-00035-bf52d0eb4f65af2d.parquet", 0, 35),
        ("train.clean-00029-of-00035-4e0a291d7b7a0800.parquet", 0, 35),
        ("train.clean-00030-of-00035-3a8118876c5a0a39.parquet", 0, 35),
        ("train.clean-00031-of-00035-437d75ee5d2aa2f8.parquet", 0, 35),
        ("train.clean-00032-of-00035-87ee705312972d84.parquet", 0, 35),
        ("train.clean-00033-of-00035-3e45321864b04aa4.parquet", 0, 35),
        ("train.clean-00034-of-00035-2e0606e24bdfa88a.parquet", 0, 35),
    ],
    "hifi_8051": [
        ("train.other-00037-of-00054-c097545108cfbfd8.parquet", 6, 36),
        ("train.other-00038-of-00054-fdb40b197055f845.parquet", 0, 36),
        ("train.other-00039-of-00054-6c2dca01d3146467.parquet", 0, 36),
        ("train.other-00040-of-00054-fb65f1202db98a48.parquet", 0, 36),
        ("train.other-00041-of-00054-1dc6f2aa4448aae1.parquet", 0, 36),
        ("train.other-00042-of-00054-9b1ef3bc23dfd31e.parquet", 0, 36),
        ("train.other-00043-of-00054-1d1c672732ace215.parquet", 0, 36),
        ("train.other-00044-of-00054-d9de5920be862dec.parquet", 0, 36),
        ("train.other-00045-of-00054-2d2f14f8dba44a83.parquet", 0, 36),
        ("train.other-00046-of-00054-2ceb06d40857758b.parquet", 0, 8),
    ],
    "hifi_9136": [
        ("train.other-00046-of-00054-2ceb06d40857758b.parquet", 8, 36),
        ("train.other-00047-of-00054-68e3230a24ca9239.parquet", 0, 36),
        ("train.other-00048-of-00054-1d25101b6689d18f.parquet", 0, 36),
        ("train.other-00049-of-00054-9ab17ecb4c7b889f.parquet", 0, 36),
        ("train.other-00050-of-00054-e2628592cb4d2149.parquet", 0, 36),
        ("train.other-00051-of-00054-de8b8646a2b2a183.parquet", 0, 36),
        ("train.other-00052-of-00054-65c85da1bea5477d.parquet", 0, 36),
        ("train.other-00053-of-00054-a1ec79929d84b235.parquet", 0, 36),
    ],
    "hifi_11614": [
        ("train.other-00000-of-00054-ab032071be687451.parquet", 0, 36),
        ("train.other-00001-of-00054-8d0ea75075aea9c2.parquet", 0, 36),
        ("train.other-00002-of-00054-1695924553921525.parquet", 0, 36),
        ("train.other-00003-of-00054-b49f12284c62d486.parquet", 0, 36),
        ("train.other-00004-of-00054-bb7f0ac7fec8d01a.parquet", 0, 36),
        ("train.other-00005-of-00054-7c8c9616d376333a.parquet", 0, 36),
        ("train.other-00006-of-00054-05efa8f94466152e.parquet", 0, 36),
        ("train.other-00007-of-00054-c2e9792616982a1e.parquet", 0, 36),
        ("train.other-00008-of-00054-c08d3c88897bbc14.parquet", 0, 8),
    ],
    "hifi_11697": [
        ("train.other-00008-of-00054-c08d3c88897bbc14.parquet", 8, 36),
        ("train.other-00009-of-00054-057ecec7360c29c4.parquet", 0, 36),
        ("train.other-00010-of-00054-fee625cf7a009646.parquet", 0, 36),
        ("train.other-00011-of-00054-f1242585d9ef171e.parquet", 0, 36),
        ("train.other-00012-of-00054-c93ca2e6b0e442b8.parquet", 0, 36),
        ("train.other-00013-of-00054-10017246b3aced3b.parquet", 0, 36),
        ("train.other-00014-of-00054-4ef0518ed8144919.parquet", 0, 2),
    ],
    "hifi_12787": [
        ("train.other-00014-of-00054-4ef0518ed8144919.parquet", 2, 36),
        ("train.other-00015-of-00054-a49908e649b17337.parquet", 0, 36),
        ("train.other-00016-of-00054-5bfa76d661e5f6e2.parquet", 0, 36),
        ("train.other-00017-of-00054-6daf6f793698c098.parquet", 0, 36),
        ("train.other-00018-of-00054-88d772a894be5fe1.parquet", 0, 36),
        ("train.other-00019-of-00054-11ae1382074798b2.parquet", 0, 36),
        ("train.other-00020-of-00054-3b143f3d6e13e4cd.parquet", 0, 36),
        ("train.other-00021-of-00054-e43edf9883dd100f.parquet", 0, 36),
        ("train.other-00022-of-00054-0aabda2580eadb61.parquet", 0, 26),
    ],
}


def log(*args):
    print(*args, flush=True)


def session():
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    return LOCAL.session


def backoff(attempt, error):
    if attempt + 1 == TRIES:
        raise error
    wait = min(60, 2 ** attempt)
    log(f"retry {attempt + 1}/{TRIES - 1} in {wait}s: {error}")
    time.sleep(wait)


def http_get(url, headers=None):
    for attempt in range(TRIES):
        try:
            r = session().get(url, headers=headers, timeout=TIMEOUT)
        except TRANSIENT as e:
            backoff(attempt, e)
            continue
        if r.status_code in RETRY_STATUS:
            r.close()
            backoff(attempt, requests.HTTPError(f"HTTP {r.status_code} for {url}"))
            continue
        r.raise_for_status()
        return r


class HttpRange(io.RawIOBase):
    def __init__(self, url):
        super().__init__()
        self.url = url
        self.pos = 0
        r = http_get(url, {"Range": "bytes=0-0"})
        if r.status_code != 206:
            raise RuntimeError(f"no range support: HTTP {r.status_code} for {url}")
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = (0, self.pos, self.size)[whence] + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.pos + n, self.size)
        if end <= self.pos:
            return b""
        r = http_get(self.url, {"Range": f"bytes={self.pos}-{end - 1}"})
        if r.status_code != 206:
            raise RuntimeError(f"range ignored: HTTP {r.status_code} for {self.url}")
        self.pos += len(r.content)
        return r.content

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def read_group(url, group, speaker):
    table = pq.ParquetFile(HttpRange(url)).read_row_group(group, columns=["speaker", "duration", "audio"])
    rows = zip(table.column("speaker").to_pylist(), table.column("duration").to_pylist(), table.column("audio").to_pylist())
    return [(dur, audio["bytes"]) for spk, dur, audio in rows if str(spk) == speaker]


def fetch_speaker(name, shards, out_dir, hours, threads):
    speaker = name.split("_", 1)[1]
    spk_dir = os.path.join(out_dir, name)
    if os.path.exists(os.path.join(spk_dir, ".done")):
        log(f"{name}: already complete, skipping")
        return
    shutil.rmtree(spk_dir, ignore_errors=True)
    os.makedirs(spk_dir)
    target = hours * 3600
    groups = collections.deque((HF_BASE + file, group) for file, first, last in shards for group in range(first, last + 1))
    pending = collections.deque()
    total = 0.0
    count = 0
    nbytes = 0
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
        try:
            while total < target and (groups or pending):
                while groups and len(pending) < 2 * threads:
                    url, group = groups.popleft()
                    pending.append((group, pool.submit(read_group, url, group, speaker)))
                group, future = pending.popleft()
                for dur, data in future.result():
                    if total >= target:
                        break
                    ext = AUDIO_EXT.get(data[:4])
                    if ext is None:
                        raise RuntimeError(f"{name}: unknown audio header {data[:4]!r}")
                    with open(os.path.join(spk_dir, f"{count}{ext}"), "wb") as f:
                        f.write(data)
                    count += 1
                    nbytes += len(data)
                    total += dur
                log(f"{name}: row group {group}, {count} utterances, {total / 3600:.3f} h")
        finally:
            for _, future in pending:
                future.cancel()
    with open(os.path.join(spk_dir, ".done"), "w") as f:
        f.write(f"hours={total / 3600:.4f} files={count} bytes={nbytes}\n")
    log(f"{name}: complete, {count} files, {total / 3600:.3f} h")


def download_vocalset(path):
    for attempt in range(TRIES):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have == VOCALSET_SIZE:
            break
        if have > VOCALSET_SIZE:
            os.remove(path)
            continue
        try:
            r = session().get(VOCALSET_URL, headers={"Range": f"bytes={have}-"} if have else None, stream=True, timeout=TIMEOUT)
            if r.status_code in RETRY_STATUS:
                r.close()
                backoff(attempt, requests.HTTPError(f"HTTP {r.status_code} for VocalSet"))
                continue
            r.raise_for_status()
            log(f"vocalset: HTTP {r.status_code}, resuming at byte {have if r.status_code == 206 else 0} of {VOCALSET_SIZE}")
            with r, open(path, "ab" if r.status_code == 206 else "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        except TRANSIENT as e:
            backoff(attempt, e)
    if os.path.getsize(path) != VOCALSET_SIZE:
        raise RuntimeError(f"VocalSet download incomplete after {TRIES} tries; rerun to resume")
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)
    if digest.hexdigest() != VOCALSET_MD5:
        os.remove(path)
        raise RuntimeError("VocalSet md5 mismatch; the zip was removed, rerun to download it again")


def extract_singer(zf, k, out_dir):
    singer_dir = os.path.join(out_dir, f"vocalset_f{k}")
    prefix = f"FULL/female{k}/"
    shutil.rmtree(singer_dir, ignore_errors=True)
    os.makedirs(singer_dir)
    members = [
        m for m in zf.infolist()
        if m.filename.startswith(prefix) and m.filename.lower().endswith(".wav") and not os.path.basename(m.filename).startswith("._")
    ]
    nbytes = 0
    for m in members:
        rel = m.filename[len(prefix):]
        if ".." in rel.split("/"):
            raise RuntimeError(f"unsafe member name: {m.filename}")
        dest = os.path.join(singer_dir, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with zf.open(m) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst)
        nbytes += m.file_size
    with open(os.path.join(singer_dir, ".done"), "w") as f:
        f.write(f"files={len(members)} bytes={nbytes}\n")
    log(f"vocalset_f{k}: complete, {len(members)} wav files, {nbytes / 2**20:.1f} MiB")


def vocalset(out_dir):
    pending = [k for k in VOCALSET_SINGERS if not os.path.exists(os.path.join(out_dir, f"vocalset_f{k}", ".done"))]
    zip_path = os.path.join(out_dir, "_vocalset.zip")
    if pending:
        download_vocalset(zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            for k in pending:
                extract_singer(zf, k, out_dir)
    if os.path.exists(zip_path):
        os.remove(zip_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--speakers", default=",".join(SHARDS))
    parser.add_argument("--no-vocalset", action="store_true")
    args = parser.parse_args()
    names = [s.strip() for s in args.speakers.split(",") if s.strip()]
    unknown = [s for s in names if s not in SHARDS]
    if unknown:
        parser.error(f"unknown speakers: {', '.join(unknown)}")
    if args.hours <= 0 or args.threads < 1:
        parser.error("--hours and --threads must be positive")
    os.makedirs(args.out, exist_ok=True)
    for name in names:
        fetch_speaker(name, SHARDS[name], args.out, args.hours, args.threads)
    dirs = [os.path.join(args.out, name) for name in names]
    if not args.no_vocalset:
        vocalset(args.out)
        dirs += [os.path.join(args.out, f"vocalset_f{k}") for k in VOCALSET_SINGERS]
    for d in dirs:
        with open(os.path.join(d, ".done")) as f:
            log(os.path.basename(d), f.read().strip())


if __name__ == "__main__":
    main()
