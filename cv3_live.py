import argparse, logging, os, queue, sys, threading, time
from pathlib import Path
import numpy as np, librosa, soundfile as sf, onnxruntime as ort, torch, torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi, whisper

ROOT = Path.home() / "vc/cosyvoice3"
sys.path.insert(0, str(ROOT / "repo"))
sys.path.insert(0, str(ROOT / "repo/third_party/Matcha-TTS"))
from hyperpyyaml import load_hyperpyyaml

TOK = 640
LOOK = 3


class Engine:
    def __init__(self, model_dir=ROOT / "model"):
        self.dev = torch.device("cuda")
        with open(model_dir / "cosyvoice3_vc.yaml") as f:
            cfg = load_hyperpyyaml(f, overrides={"qwen_pretrain_path": str(model_dir / "CosyVoice-BlankEN")})
        self.feat = cfg["feat_extractor"]
        self.flow = cfg["flow"]
        self.flow.load_state_dict(torch.load(model_dir / "flow.pt", map_location=self.dev, weights_only=True))
        self.flow.to(self.dev).eval()
        self.hift = cfg["hift"]
        sd = torch.load(model_dir / "hift.pt", map_location=self.dev, weights_only=True)
        self.hift.load_state_dict({k.replace("generator.", ""): v for k, v in sd.items()})
        self.hift.to(self.dev).eval()
        o = ort.SessionOptions()
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.tok = ort.InferenceSession(str(model_dir / "speech_tokenizer_v3.onnx"), o, providers=["CUDAExecutionProvider"])
        self.cam = ort.InferenceSession(str(model_dir / "campplus.onnx"), o, providers=["CPUExecutionProvider"])

    def tokenize(self, a16):
        m = whisper.log_mel_spectrogram(torch.from_numpy(a16)[None], n_mels=128)
        i = self.tok.get_inputs()
        t = self.tok.run(None, {i[0].name: m.numpy(), i[1].name: np.array([m.shape[2]], dtype=np.int32)})[0].flatten()
        return torch.tensor(t, dtype=torch.int32, device=self.dev)

    @torch.inference_mode()
    def set_target(self, wav, prompt_sec):
        a16 = librosa.load(wav, sr=16000)[0]
        f = kaldi.fbank(torch.from_numpy(a16)[None], num_mel_bins=80, dither=0, sample_frequency=16000)
        f = f - f.mean(0, keepdim=True)
        e = torch.tensor(self.cam.run(None, {self.cam.get_inputs()[0].name: f[None].numpy()})[0], device=self.dev)
        self.spk = self.flow.spk_embed_affine_layer(F.normalize(e, dim=1))
        a16 = a16[-int(prompt_sec * 16000):]
        a24 = librosa.load(wav, sr=24000)[0][-int(prompt_sec * 24000):]
        tok = self.tokenize(a16)
        mel = self.feat(torch.from_numpy(a24)[None]).squeeze(0).to(self.dev)
        n = min(tok.shape[0], mel.shape[1] // 2)
        self.ptok, self.pmel = tok[-n:], mel[:, -2 * n:]

    @torch.inference_mode()
    def flow_mel(self, ctx_tok, ctx_mel, new_tok, steps, cfg):
        t = torch.cat([self.ptok, ctx_tok, new_tok])[None]
        x = self.flow.input_embedding(torch.clamp(t, min=0))
        h = self.flow.pre_lookahead_layer(x[:, :-LOOK], context=x[:, -LOOK:]).repeat_interleave(2, dim=1)
        cond_mel = torch.cat([self.pmel, ctx_mel], dim=1)
        m1 = cond_mel.shape[1]
        cond = torch.zeros(1, 80, h.shape[1], device=self.dev)
        cond[0, :, :m1] = cond_mel
        mask = torch.ones(1, 1, h.shape[1], device=self.dev)
        mel = self.ode(h.transpose(1, 2).contiguous(), mask, cond, steps, cfg)
        return mel[0, :, m1:].float()

    def ode(self, mu, mask, cond, steps, cfg):
        d = self.flow.decoder
        x = d.rand_noise[:, :, :mu.shape[2]].to(self.dev)
        ts = torch.linspace(0, 1, steps + 1, device=self.dev)
        if d.t_scheduler == "cosine":
            ts = 1 - torch.cos(ts * 0.5 * torch.pi)
        z = torch.zeros_like
        for i in range(steps):
            t, dt = ts[i:i + 1], ts[i + 1] - ts[i]
            if cfg > 0:
                v = d.estimator(torch.cat([x, x]), torch.cat([mask, mask]), torch.cat([mu, z(mu)]), t.repeat(2), torch.cat([self.spk, z(self.spk)]), torch.cat([cond, z(cond)]), streaming=False)
                v = (1 + cfg) * v[:1] - cfg * v[1:]
            else:
                v = d.estimator(x, mask, mu, t, self.spk, cond, streaming=False)
            x = x + dt * v
        return x


class Stream:
    def __init__(self, eng, hop=12, ctx=50, steps=6, win_sec=4.0, margin=4, voc_ctx=40, cfg=0.7):
        self.cfg = cfg
        self.e, self.hop, self.ctx, self.steps, self.margin, self.voc_ctx = eng, hop, ctx, steps, margin, voc_ctx
        self.win = int(win_sec * 16000) // TOK * TOK
        self.audio = np.zeros(0, np.float32)
        self.base = 0
        self.tok = torch.zeros(0, dtype=torch.int32, device=eng.dev)
        self.mel = torch.zeros(80, 0, device=eng.dev)
        self.mel_base = 0
        self.voc_done = 0

    def push(self, a16):
        self.audio = np.concatenate([self.audio, a16.astype(np.float32)])
        out = []
        while True:
            y = self.step()
            if y is None:
                break
            out.append(y)
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    @torch.inference_mode()
    def step(self):
        e = self.e
        total = self.base + len(self.audio)
        avail = total // TOK - self.margin
        done = self.mel_base // 2 + self.mel.shape[1] // 2
        if avail - LOOK - done < self.hop:
            return None
        end = (done + self.hop + LOOK) * TOK + self.margin * TOK
        start = max(0, end - self.win)
        a = self.audio[start - self.base:end - self.base]
        wt = e.tokenize(a)
        k0 = done - start // TOK
        new_tok = wt[k0:k0 + self.hop + LOOK]
        if new_tok.shape[0] < self.hop + LOOK:
            new_tok = F.pad(new_tok, (0, self.hop + LOOK - new_tok.shape[0]), value=int(new_tok[-1]))
        c = min(self.ctx, self.tok.shape[0])
        ctx_tok = self.tok[self.tok.shape[0] - c:]
        ctx_mel = self.mel[:, self.mel.shape[1] - 2 * c:]
        mel = e.flow_mel(ctx_tok, ctx_mel, new_tok, self.steps, self.cfg)
        self.tok = torch.cat([self.tok, new_tok[:self.hop]])
        self.mel = torch.cat([self.mel, mel], dim=1)
        keep = max(self.ctx * 2, self.voc_ctx + 64)
        if self.mel.shape[1] > keep:
            drop = self.mel.shape[1] - keep
            self.mel = self.mel[:, drop:]
            self.mel_base += drop
            self.tok = self.tok[-self.ctx:] if self.tok.shape[0] > self.ctx else self.tok
        cut = max(0, (end - self.win) - self.base)
        cut = min(cut, start - self.base)
        if cut > 0:
            self.audio = self.audio[cut:]
            self.base += cut
        mel_end = self.mel_base + self.mel.shape[1]
        s = max(self.mel_base, self.voc_done - self.voc_ctx)
        wav, _ = e.hift.inference(speech_feat=self.mel[:, s - self.mel_base:][None], finalize=False)
        wav = wav[0, (self.voc_done - s) * 480:]
        self.voc_done += wav.shape[0] // 480
        return wav.cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", nargs="+")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--max-backlog", type=float, default=1.5)
    p.add_argument("--ref", default=str(Path.home() / "vc/seedvc/in/ref/hifi-tts_92/scarletletter_10_hawthorne_0419.wav"))
    p.add_argument("--out-dir")
    p.add_argument("--prompt-sec", type=float, default=3.0)
    p.add_argument("--hop", type=int, default=25)
    p.add_argument("--ctx", type=int, default=25)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--margin", type=int, default=4)
    p.add_argument("--win-sec", type=float, default=4.0)
    p.add_argument("--cfg", type=float, default=0.7)
    a = p.parse_args()
    logging.disable(logging.WARNING)
    eng = Engine()
    eng.set_target(a.ref, a.prompt_sec)
    hop_s = a.hop * TOK
    if a.serve:
        serve(eng, a, hop_s)
        os._exit(0)
    for src in a.src:
        st = Stream(eng, a.hop, a.ctx, a.steps, a.win_sec, a.margin, cfg=a.cfg)
        x = np.concatenate([librosa.load(src, sr=16000)[0], np.zeros(16000, np.float32)])
        outs, times = [], []
        for i in range(0, len(x), hop_s):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs.append(st.push(x[i:i + hop_s]))
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        y = np.concatenate(outs)
        o = Path(a.out_dir) / Path(src).parent.name / Path(src).name
        o.parent.mkdir(parents=True, exist_ok=True)
        sf.write(o, y, 24000)
        t = np.array(times[3:])
        hop_sec = hop_s / 16000
        lat = hop_sec + (a.margin + LOOK) * TOK / 16000 + 0.16 + np.percentile(t, 95)
        print(f"{Path(a.out_dir).name} {Path(src).name} hop={hop_sec:.2f}s compute mean={t.mean():.3f}s p95={np.percentile(t,95):.3f}s max={t.max():.3f}s load={t.mean()/hop_sec:.2f} est_latency={lat:.2f}s", flush=True)


def serve(eng, a, hop_s):
    w = Stream(eng, a.hop, a.ctx, a.steps, a.win_sec, a.margin, cfg=a.cfg)
    rng = np.random.default_rng(0)
    for _ in range(6):
        w.push(rng.normal(0, 0.01, hop_s).astype(np.float32))
    st = Stream(eng, a.hop, a.ctx, a.steps, a.win_sec, a.margin, cfg=a.cfg)
    q = queue.Queue()

    def reader():
        f = sys.stdin.buffer
        while b := f.read1(65536):
            q.put(b)
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    print("READY", file=sys.stderr, flush=True)
    buf, out, first = bytearray(), sys.stdout.buffer, True
    limit = int((a.max_backlog * 16000 + hop_s) * 2)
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
        if first:
            first = False
            del buf[:max(0, n - hop_s * 2)]
            n = len(buf) // 2 * 2
        if n > limit:
            print(f"dropped {(n - hop_s * 2) / 32000:.2f}s backlog", file=sys.stderr, flush=True)
            del buf[:n - hop_s * 2]
            n = hop_s * 2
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
            if time.perf_counter() - t > 0.9 * hop_s / 16000:
                print(f"slow step: in={(st.base + len(st.audio)) / 16000:.2f}s out={st.voc_done * 0.02:.2f}s step={time.perf_counter() - t:.3f}s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
