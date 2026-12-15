import argparse, os, queue, sys, threading, time
from pathlib import Path
import numpy as np
from scipy.signal import firwin, lfilter, lfilter_zi

APPLIO = Path.home() / "vc/rvc/applio"
IN_SR, OUT_SR = 48000, 24000


class Decimator:
    def __init__(self):
        self.taps = firwin(95, 11000, fs=IN_SR)
        self.zi = lfilter_zi(self.taps, 1.0) * 0

    def __call__(self, y):
        z, self.zi = lfilter(self.taps, 1.0, y, zi=self.zi)
        return z[::2].astype(np.float32)


class Stream:
    def __init__(self, vc, a):
        self.vc, self.a = vc, a
        self.block = vc.block_frame
        self.buf = np.zeros(0, np.float32)
        self.down = Decimator()

    def push(self, x):
        self.buf = np.concatenate([self.buf, x])
        outs = []
        while len(self.buf) >= self.block:
            b, self.buf = self.buf[:self.block], self.buf[self.block:]
            y, _ = self.vc.process_audio(b, self.a.pitch, self.a.index_rate if self.a.index else 0, self.a.protect)
            outs.append(self.down(np.asarray(y, np.float32)))
        return np.concatenate(outs) if outs else np.zeros(0, np.float32)


def load(a):
    os.chdir(APPLIO)
    sys.path.insert(0, str(APPLIO))
    from rvc.realtime.core import VoiceChanger
    block = round(a.block_sec * 100) * 480
    vc = VoiceChanger(block, a.crossfade_sec, a.extra_sec, model_path=a.model, index_path=a.index or "", f0_method="rmvpe", embedder_model="contentvec", silent_threshold=a.gate)
    rng = np.random.default_rng(0)
    for _ in range(4):
        vc.process_audio(rng.normal(0, 0.05, block).astype(np.float32), a.pitch, a.index_rate if a.index else 0, a.protect)
    vc.vc_model.realloc(vc.block_frame, vc.extra_frame, vc.crossfade_frame, vc.sola_search_frame)
    vc.generate_strength()
    return vc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", nargs="*")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--out-dir")
    p.add_argument("--model", required=True)
    p.add_argument("--index")
    p.add_argument("--index-rate", type=float, default=0.5)
    p.add_argument("--pitch", type=int, default=12)
    p.add_argument("--protect", type=float, default=0.33)
    p.add_argument("--gate", type=float, default=-42.0)
    p.add_argument("--block-sec", type=float, default=0.25)
    p.add_argument("--extra-sec", type=float, default=0.5)
    p.add_argument("--crossfade-sec", type=float, default=0.05)
    p.add_argument("--max-backlog", type=float, default=1.0)
    a = p.parse_args()
    srcs = [str(Path(s).resolve()) for s in a.src]
    a.model = str(Path(a.model).expanduser().resolve())
    a.index = str(Path(a.index).expanduser().resolve()) if a.index else None
    out_dir = Path(a.out_dir).resolve() if a.out_dir else None
    audio_out = None
    if a.serve:
        audio_out = os.fdopen(os.dup(1), "wb")
        os.dup2(2, 1)
        sys.stdout = sys.stderr
    vc = load(a)
    if a.serve:
        serve(vc, a, audio_out)
        os._exit(0)
    import librosa, soundfile as sf, torch
    hop = vc.block_frame
    for src in srcs:
        vc.vc_model.realloc(vc.block_frame, vc.extra_frame, vc.crossfade_frame, vc.sola_search_frame)
        vc.generate_strength()
        st = Stream(vc, a)
        x = np.concatenate([librosa.load(src, sr=IN_SR)[0], np.zeros(IN_SR, np.float32)])
        outs, times = [], []
        for i in range(0, len(x), hop):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs.append(st.push(x[i:i + hop]))
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        y = np.concatenate(outs)
        o = out_dir / Path(src).parent.name / Path(src).name
        o.parent.mkdir(parents=True, exist_ok=True)
        sf.write(o, y, OUT_SR)
        t = np.array(times[3:])
        blk = hop / IN_SR
        lat = blk + a.crossfade_sec + 0.01 + np.percentile(t, 95)
        print(f"{out_dir.name} {Path(src).name} block={blk:.2f}s compute mean={t.mean():.3f}s p95={np.percentile(t, 95):.3f}s max={t.max():.3f}s load={t.mean() / blk:.2f} est_latency={lat:.2f}s", flush=True)


def serve(vc, a, out):
    st = Stream(vc, a)
    q = queue.Queue()

    def reader():
        f = sys.stdin.buffer
        while b := f.read1(65536):
            q.put(b)
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    print("READY", file=sys.stderr, flush=True)
    hop = vc.block_frame
    buf = bytearray()
    limit = int((a.max_backlog * IN_SR + hop) * 2)
    while True:
        b = q.get()
        while b is not None:
            buf += b
            try:
                b = q.get_nowait()
            except queue.Empty:
                break
        if b is None:
            break
        n = len(buf) // 2 * 2
        if n > limit:
            keep = (n - hop * 2) // 2 * 2
            print(f"dropped {(n - hop * 2) / (IN_SR * 2):.2f}s backlog", file=sys.stderr, flush=True)
            del buf[:keep]
            n = len(buf) // 2 * 2
        x = np.frombuffer(bytes(buf[:n]), np.int16).astype(np.float32) / 32768
        del buf[:n]
        t = time.perf_counter()
        y = st.push(x)
        if len(y):
            try:
                out.write((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
                out.flush()
            except BrokenPipeError:
                break
            blocks = len(y) * 2 / hop
            if time.perf_counter() - t > 0.9 * blocks * hop / IN_SR:
                print(f"slow step: blocks={blocks:.0f} step={time.perf_counter() - t:.3f}s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
