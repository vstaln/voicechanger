import argparse, glob, math, os, random, time
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader
from model import Encoder, SR, HOP, n_frames, causal_spec, f0_to_frames, pitch_target, decode_pitch

SEG = 187 * HOP
WARM = 54
VAL = int(os.environ.get("VC_VAL", 200))
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load24(path):
    x, r = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(1))
    return torchaudio.functional.resample(x, r, SR) if r != SR else x


@torch.no_grad()
def make_labels(src, work):
    from transformers import HubertModel
    from sklearn.cluster import MiniBatchKMeans
    from f0 import F0Tracker
    os.makedirs(f"{work}/wav", exist_ok=True)
    os.makedirs(f"{work}/lab", exist_ok=True)
    files = sorted(f for e in ("wav", "flac") for f in glob.glob(f"{src}/**/*.{e}", recursive=True))
    print(len(files), "files", flush=True)
    hub = HubertModel.from_pretrained("facebook/hubert-base-ls960", num_hidden_layers=7).to(DEV).eval()
    hub = hub.half() if DEV == "cuda" else hub
    feats = lambda x16: hub(x16[None].to(DEV).to(next(hub.parameters()).dtype)).last_hidden_state[0].float()
    if not os.path.exists(f"{work}/km.npy"):
        pool = []
        for f in random.Random(0).sample(files, min(int(os.environ.get("VC_KM_FILES", 1500)), len(files))):
            h = feats(torchaudio.functional.resample(load24(f), SR, 16000))
            pool.append(h[torch.rand(len(h)) < 0.3].cpu().numpy())
        km = MiniBatchKMeans(int(os.environ.get("VC_UNITS", 100)), batch_size=10000, n_init=3, max_iter=200, random_state=0).fit(np.concatenate(pool))
        np.save(f"{work}/km.npy", km.cluster_centers_.astype(np.float32))
        print("kmeans done, inertia", km.inertia_, flush=True)
    C = torch.from_numpy(np.load(f"{work}/km.npy")).to(DEV)
    tr = F0Tracker()
    rows = []
    t0 = time.time()
    for i, f in enumerate(files):
        x = load24(f)
        if len(x) < SEG + HOP:
            continue
        x = x / (x.abs().max() + 1e-8) * 0.9
        x16 = torchaudio.functional.resample(x, SR, 16000)
        h = feats(x16)
        u = torch.cdist(h, C).argmin(1).cpu()
        T = n_frames(len(x))
        idx = ((torch.arange(T) * (16000 * HOP / SR) - 200) / 320).round().long().clamp(0, len(u) - 1)
        f0, _ = tr(x16.numpy())
        np.save(f"{work}/wav/{i}.npy", (x.numpy() * 32767).astype(np.int16))
        np.savez(f"{work}/lab/{i}.npz", units=u[idx].numpy().astype(np.uint8), f0=f0_to_frames(f0, T).numpy().astype(np.float32))
        rows.append((i, len(x)))
        if i % 2000 == 0:
            print(f"labels {i}/{len(files)} {(time.time() - t0) / 60:.1f}min", flush=True)
    with open(f"{work}/index.tsv", "w") as fh:
        fh.writelines(f"{i}\t{n}\n" for i, n in rows)


class Segs(Dataset):
    def __init__(self, work, ids):
        self.work, self.ids = work, ids
        self.w = np.array([n for _, n in ids], dtype=np.float64)
        self.w /= self.w.sum()

    def __len__(self):
        return 10 ** 9

    def __getitem__(self, _):
        i, n = self.ids[np.random.choice(len(self.ids), p=self.w)]
        m = np.random.randint(0, (n - SEG) // HOP)
        x = np.load(f"{self.work}/wav/{i}.npy", mmap_mode="r")[m * HOP: m * HOP + SEG].astype(np.float32) / 32767
        lab = np.load(f"{self.work}/lab/{i}.npz")
        T = n_frames(SEG)
        return torch.from_numpy(x), torch.from_numpy(lab["units"][m:m + T].astype(np.int64)), torch.from_numpy(lab["f0"][m:m + T])


def augment(x):
    B = x.shape[0]
    a = torch.empty(B, 1, device=x.device).uniform_(-0.6, 0.9)
    x = torch.cat([x[:, :1], x[:, 1:] - a * x[:, :-1]], 1)
    x = x / (x.abs().amax(1, keepdim=True) + 1e-8)
    x = x * 10 ** (torch.empty(B, 1, device=x.device).uniform_(-30, -1) / 20)
    snr = torch.empty(B, 1, device=x.device).uniform_(10, 50)
    p = x.pow(2).mean(1, keepdim=True)
    noisy = (torch.rand(B, 1, device=x.device) < 0.6).float()
    return x + noisy * torch.randn_like(x) * torch.sqrt(p / 10 ** (snr / 10))


def losses(enc, x, u, f0):
    _, ul, pl, _ = enc(causal_spec(x))
    ul, pl, u, f0 = ul[..., WARM:], pl[..., WARM:], u[:, WARM:], f0[:, WARM:]
    ce = F.cross_entropy(ul.float(), u)
    bce = F.binary_cross_entropy_with_logits(pl.float(), pitch_target(f0), reduction="sum") / (pl.shape[0] * pl.shape[-1])
    return ce, bce, ul, pl, u, f0


@torch.no_grad()
def evaluate(enc, dl):
    enc.eval()
    acc, rpa, vacc, n = 0, 0, 0, 0
    for k, (x, u, f0) in enumerate(dl):
        if k == int(os.environ.get("VC_EVAL_BATCHES", 20)):
            break
        x, u, f0 = augment(x.to(DEV)), u.to(DEV), f0.to(DEV)
        ce, bce, ul, pl, u, f0 = losses(enc, x, u, f0)
        pf = decode_pitch(pl.float())
        v = f0 > 0
        acc += (ul.argmax(1) == u).float().mean().item()
        both = v & (pf > 0)
        cerr = (1200 * torch.log2(pf.clamp(min=1) / f0.clamp(min=1))).abs()
        rpa += ((cerr < 50) & both).float().sum().item() / max(1, v.sum().item())
        vacc += ((pf > 0) == v).float().mean().item()
        n += 1
    enc.train()
    return acc / n, rpa / n, vacc / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("work")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(f"{a.work}/index.tsv"):
        make_labels(a.src, a.work)
    ids = [tuple(map(int, l.split())) for l in open(f"{a.work}/index.tsv")]
    random.Random(0).shuffle(ids)
    val, trn = ids[:VAL], ids[VAL:]
    print(len(trn), "train files", sum(n for _, n in trn) / SR / 3600, "hours", flush=True)
    enc = Encoder().to(DEV)
    opt = torch.optim.AdamW(enc.parameters(), a.lr, betas=(0.9, 0.98), weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    step = 0
    if os.path.exists(f"{a.out}/enc_last.pt"):
        st = torch.load(f"{a.out}/enc_last.pt", map_location=DEV, weights_only=True)
        enc.load_state_dict(st["enc"]); opt.load_state_dict(st["opt"]); step = st["step"]
        print("resumed at", step, flush=True)
    sched = lambda s: min(1.0, s / 1000) * (0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.97 + 0.03)
    tl = DataLoader(Segs(a.work, trn), batch_size=a.bs, num_workers=int(os.environ.get("VC_WORKERS", 4)), pin_memory=True, persistent_workers=int(os.environ.get("VC_WORKERS", 4)) > 0)
    vl = DataLoader(Segs(a.work, val), batch_size=a.bs, num_workers=0)
    for x, u, f0 in tl:
        if step >= a.steps or time.time() - t0 > a.hours * 3600:
            break
        for pg in opt.param_groups:
            pg["lr"] = a.lr * sched(step)
        x = augment(x.to(DEV, non_blocking=True))
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            ce, bce, *_ = losses(enc, x, u.to(DEV), f0.to(DEV))
        loss = ce + bce
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0)
        scaler.step(opt); scaler.update()
        step += 1
        if step % 200 == 0:
            print(f"step {step} ce={ce.item():.3f} pitch_bce={bce.item():.3f} lr={a.lr * sched(step):.2e} {(time.time() - t0) / 60:.0f}min", flush=True)
        if step % int(os.environ.get("VC_EVAL_EVERY", 2000)) == 0:
            acc, rpa, vacc = evaluate(enc, vl)
            print(f"EVAL step {step} unit_acc={acc:.3f} pitch_rpa50={rpa:.3f} voicing_acc={vacc:.3f}", flush=True)
            torch.save({"enc": enc.state_dict(), "opt": opt.state_dict(), "step": step}, f"{a.out}/enc_last.pt.tmp")
            os.replace(f"{a.out}/enc_last.pt.tmp", f"{a.out}/enc_last.pt")
            torch.save(enc.state_dict(), f"{a.out}/encoder.pt")
    torch.save({"enc": enc.state_dict(), "opt": opt.state_dict(), "step": step}, f"{a.out}/enc_last.pt")
    torch.save(enc.state_dict(), f"{a.out}/encoder.pt")
    acc, rpa, vacc = evaluate(enc, vl)
    print(f"FINAL step {step} unit_acc={acc:.3f} pitch_rpa50={rpa:.3f} voicing_acc={vacc:.3f}", flush=True)


if __name__ == "__main__":
    main()
