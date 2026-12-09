import argparse, glob, math, os, random, time
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import HubertModel
from vocos.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator
from vocos.loss import DiscriminatorLoss, GeneratorLoss, FeatureMatchingLoss, MelSpecReconstructionLoss
from model import Generator, SR, SR_IN, HOP, n_frames, align_content, frame_energy, f0_to_frames

N = 16128
N16 = N * SR_IN // SR
T = n_frames(N)
CTXL = SR_IN
CTXR = SR_IN // 10
K = 4


class Clips(Dataset):
    def __init__(self, root, ids):
        self.root = root
        self.ids = [(i, n) for i, n in ids if n >= N + 768]
        self.w = np.array([n for _, n in self.ids], dtype=np.float64)
        self.w /= self.w.sum()

    def __len__(self):
        return 10 ** 9

    def __getitem__(self, _):
        i, n = self.ids[np.random.choice(len(self.ids), p=self.w)]
        m = np.random.randint(0, (n - N) // 768)
        s, s16, f = 768 * m, 512 * m, 3 * m
        y = np.load(f"{self.root}/clean/{i}.npy", mmap_mode="r")[s:s + N].astype(np.float32) / 32767
        x = np.load(f"{self.root}/pert/{i}_{np.random.randint(K)}.npy", mmap_mode="r")
        lo, hi = s16 - CTXL, s16 + N16 + CTXR
        win = np.zeros(hi - lo, np.float32)
        a, b = max(lo, 0), min(hi, len(x))
        win[a - lo:b - lo] = x[a:b].astype(np.float32) / 32767
        f0 = np.load(f"{self.root}/f0/{i}.npy", mmap_mode="r")[f:f + T].astype(np.float32)
        g = 10 ** (np.random.uniform(-10, 6) / 20)
        return torch.from_numpy(y * g), torch.from_numpy(win * g), torch.from_numpy(f0)


def content_of(hubert, x16):
    return hubert(x16).last_hidden_state.transpose(1, 2).float()


@torch.no_grad()
def convert(G, hubert, tracker, x16, shift):
    f0, _ = tracker(x16)
    dev = next(G.parameters()).device
    t = torch.from_numpy(x16)[None].to(dev)
    nt = n_frames(len(x16) * SR // SR_IN)
    f0 = f0_to_frames(f0 * 2 ** (shift / 12), nt)[None].to(dev)
    c = align_content(content_of(hubert, t.to(next(hubert.parameters()).dtype)), nt, 0)
    return G(c, f0, frame_energy(t, nt, 0))[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--resume", default="")
    ap.add_argument("--vocos", required=True)
    ap.add_argument("--eval", nargs="*", default=[])
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--hours", type=float, default=11.3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--mel_only", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--eval_every", type=int, default=5000)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(f"{a.out}/samples", exist_ok=True)
    ids = [tuple(map(int, l.split())) for l in open(f"{a.data}/index.tsv")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    G = Generator().to(dev)
    mpd, mrd = MultiPeriodDiscriminator().to(dev), MultiResolutionDiscriminator().to(dev)
    oG = torch.optim.AdamW(G.parameters(), a.lr, betas=(0.8, 0.9))
    oD = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), a.lr, betas=(0.8, 0.9))
    step = 0
    ck = a.resume if a.resume else (f"{a.out}/last.pt" if os.path.exists(f"{a.out}/last.pt") else "")
    if ck:
        st = torch.load(ck, map_location=dev, weights_only=True)
        G.load_state_dict(st["G"]); mpd.load_state_dict(st["mpd"]); mrd.load_state_dict(st["mrd"])
        oG.load_state_dict(st["oG"]); oD.load_state_dict(st["oD"]); step = st["step"]
        print("resumed", ck, "at", step, flush=True)
    else:
        G.load_vocos(torch.load(a.vocos, map_location=dev, weights_only=True))
    sched = lambda s: 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.95 + 0.05
    hubert = HubertModel.from_pretrained("facebook/hubert-base-ls960", num_hidden_layers=7).to(dev).eval()
    hubert = hubert.half() if dev == "cuda" else hubert
    for p in hubert.parameters():
        p.requires_grad_(False)
    mel_loss, gl, dl, fm = MelSpecReconstructionLoss().to(dev), GeneratorLoss(), DiscriminatorLoss(), FeatureMatchingLoss()
    dl_ = DataLoader(Clips(a.data, ids), batch_size=a.bs, num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
    tracker = None
    evals = []
    for p in a.eval:
        x, r = sf.read(p, dtype="float32", always_2d=True)
        import torchaudio
        evals.append((os.path.basename(p).rsplit(".", 1)[0], torchaudio.functional.resample(torch.from_numpy(x.mean(1)), r, SR_IN).numpy()))
    log = {}
    for y, x16, f0 in dl_:
        if step >= a.steps or time.time() - t0 > a.hours * 3600:
            break
        for o in (oG, oD):
            for pg in o.param_groups:
                pg["lr"] = a.lr * sched(step)
        y, x16, f0 = y.to(dev, non_blocking=True), x16.to(dev, non_blocking=True), f0.to(dev, non_blocking=True)
        with torch.no_grad():
            c = align_content(content_of(hubert, x16.to(next(hubert.parameters()).dtype)), T, CTXL)
            e = frame_energy(x16, T, CTXL)
        y_hat = G(c, f0, e)
        gan = step >= a.mel_only
        if gan:
            rp, gp, _, _ = mpd(y=y, y_hat=y_hat.detach())
            rr, gr, _, _ = mrd(y=y, y_hat=y_hat.detach())
            lp, lpr, _ = dl(rp, gp)
            lr_, lrr, _ = dl(rr, gr)
            lossD = lp / len(lpr) + 0.1 * lr_ / len(lrr)
            oD.zero_grad(set_to_none=True); lossD.backward(); oD.step()
            log["d"] = lossD.item()
        lm = mel_loss(y_hat, y)
        lossG = 45 * lm
        if gan:
            _, gp, frp, fgp = mpd(y=y, y_hat=y_hat)
            _, gr, frr, fgr = mrd(y=y, y_hat=y_hat)
            gp_, lgp = gl(gp); gr_, lgr = gl(gr)
            lossG = lossG + gp_ / len(lgp) + 0.1 * gr_ / len(lgr) + fm(frp, fgp) / len(frp) + 0.1 * fm(frr, fgr) / len(frr)
        oG.zero_grad(set_to_none=True); lossG.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), 1000)
        oG.step()
        step += 1
        log["mel"] = lm.item()
        if step % 100 == 0:
            print(f"step {step} {' '.join(f'{k}={v:.3f}' for k, v in log.items())} lr={a.lr * sched(step):.2e} {(time.time() - t0) / 60:.0f}min", flush=True)
        if step % a.ckpt_every == 0:
            torch.save({"G": G.state_dict(), "mpd": mpd.state_dict(), "mrd": mrd.state_dict(), "oG": oG.state_dict(), "oD": oD.state_dict(), "step": step}, f"{a.out}/last.pt.tmp")
            os.replace(f"{a.out}/last.pt.tmp", f"{a.out}/last.pt")
            torch.save(G.state_dict(), f"{a.out}/G.pt")
        if step % a.eval_every == 0 and evals:
            if tracker is None:
                from f0 import F0Tracker
                tracker = F0Tracker()
            G.eval()
            for name, x in evals:
                for sh in (0, -12):
                    sf.write(f"{a.out}/samples/{step:06d}_{name}_{sh:+d}.wav", convert(G, hubert, tracker, x, sh), SR)
            G.train()
    torch.save({"G": G.state_dict(), "mpd": mpd.state_dict(), "mrd": mrd.state_dict(), "oG": oG.state_dict(), "oD": oD.state_dict(), "step": step}, f"{a.out}/last.pt")
    torch.save(G.state_dict(), f"{a.out}/G.pt")
    print("stopped at step", step, flush=True)


if __name__ == "__main__":
    main()
