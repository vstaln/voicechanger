import argparse, json, math, os, random, time
import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from vocos.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator
from vocos.loss import DiscriminatorLoss, GeneratorLoss, FeatureMatchingLoss, MelSpecReconstructionLoss
from model import Encoder, Generator, SR, HOP, n_frames, causal_spec, causal_energy, decode_pitch
from prep import perturb

N = 63 * HOP
T = n_frames(N)
CTXF = 96
GCTX = 32
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Clips(Dataset):
    def __init__(self, root, ids):
        self.root = root
        self.ids = [(i, n, s) for i, n, s in ids if n >= N + 2 * HOP]
        tot = {}
        for _, n, s in self.ids:
            tot[s] = tot.get(s, 0) + n
        self.w = np.array([n * math.sqrt(tot[s]) / tot[s] for _, n, s in self.ids], dtype=np.float64)
        self.w /= self.w.sum()

    def __len__(self):
        return 10 ** 9

    def __getitem__(self, _):
        i, n, spk = self.ids[np.random.choice(len(self.ids), p=self.w)]
        m = np.random.randint(0, (n - N) // HOP)
        s = m * HOP
        x = np.load(f"{self.root}/clean/{i}.npy", mmap_mode="r")
        y = x[s:s + N].astype(np.float32) / 32767
        lo = s - CTXF * HOP
        xw = np.zeros(CTXF * HOP + N, np.float32)
        xw[max(0, -lo):] = x[max(0, lo): s + N].astype(np.float32) / 32767
        xw = perturb(xw, random.Random(np.random.randint(2 ** 31)))
        f0 = np.load(f"{self.root}/f0/{i}.npy", mmap_mode="r")
        fw = np.zeros(GCTX + T, np.float32)
        fw[max(0, GCTX - m):] = f0[max(0, m - GCTX): m + T]
        g = 10 ** (np.random.uniform(-12, 6) / 20)
        return torch.from_numpy(y * g), torch.from_numpy(xw * g), torch.from_numpy(fw), spk


def generate(G, E, xw, fw, spk):
    with torch.no_grad():
        h = E(causal_spec(xw))[0][..., CTXF - GCTX: CTXF + T]
        e = causal_energy(xw)[..., CTXF - GCTX: CTXF + T]
    y = G.synth(h, fw, e, G.spk(spk))
    return y[:, GCTX * HOP: GCTX * HOP + N]


@torch.no_grad()
def convert(G, E, x, spk, st):
    t = torch.from_numpy(x)[None].to(DEV)
    h, _, pl, _ = E(causal_spec(t))
    f0 = decode_pitch(pl)
    v = f0 > 0
    if v.sum() > 10:
        l = f0[v].log()
        m = ((l - l.mean()) / (l.std() + 1e-5) * st["sd"] + st["mu"]).clamp(math.log(st["lo"]), math.log(st["hi"]))
        f0 = f0.masked_scatter(v, m.exp())
    return G.synth(h, f0, causal_energy(t), G.spk(torch.tensor([spk], device=DEV)))[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--vocos", required=True)
    ap.add_argument("--eval", nargs="*", default=[])
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--mel_only", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--eval_every", type=int, default=5000)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(f"{a.out}/samples", exist_ok=True)
    ids = [tuple(map(int, l.split())) for l in open(f"{a.data}/index.tsv")]
    spks = json.load(open(f"{a.data}/speakers.json"))
    json.dump(spks, open(f"{a.out}/speakers.json", "w"), indent=1)
    E = Encoder().to(DEV).eval()
    E.load_state_dict(torch.load(a.encoder, map_location=DEV, weights_only=True))
    for p in E.parameters():
        p.requires_grad_(False)
    G = Generator(len(spks)).to(DEV)
    mpd, mrd = MultiPeriodDiscriminator().to(DEV), MultiResolutionDiscriminator().to(DEV)
    oG = torch.optim.AdamW(G.parameters(), a.lr, betas=(0.8, 0.9))
    oD = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), a.lr, betas=(0.8, 0.9))
    step = 0
    if os.path.exists(f"{a.out}/last.pt"):
        st = torch.load(f"{a.out}/last.pt", map_location=DEV, weights_only=True)
        G.load_state_dict(st["G"]); mpd.load_state_dict(st["mpd"]); mrd.load_state_dict(st["mrd"])
        oG.load_state_dict(st["oG"]); oD.load_state_dict(st["oD"]); step = st["step"]
        print("resumed at", step, flush=True)
    else:
        G.load_vocos(torch.load(a.vocos, map_location=DEV, weights_only=True))
    sched = lambda s: 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.95 + 0.05
    mel_loss, gl, dl, fm = MelSpecReconstructionLoss().to(DEV), GeneratorLoss(), DiscriminatorLoss(), FeatureMatchingLoss()
    loader = DataLoader(Clips(a.data, ids), batch_size=a.bs, num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
    evals = []
    for p in a.eval:
        x, r = sf.read(p, dtype="float32", always_2d=True)
        x = torch.from_numpy(x.mean(1))
        x = torchaudio.functional.resample(x, r, SR) if r != SR else x
        evals.append((os.path.basename(p).rsplit(".", 1)[0], (x / (x.abs().max() + 1e-8) * 0.5).numpy()))
    save = lambda: (torch.save({"G": G.state_dict(), "mpd": mpd.state_dict(), "mrd": mrd.state_dict(), "oG": oG.state_dict(), "oD": oD.state_dict(), "step": step}, f"{a.out}/last.pt.tmp"),
                    os.replace(f"{a.out}/last.pt.tmp", f"{a.out}/last.pt"), torch.save(G.state_dict(), f"{a.out}/G.pt"))
    log = {}
    for y, xw, fw, spk in loader:
        if step >= a.steps or time.time() - t0 > a.hours * 3600:
            break
        for o in (oG, oD):
            for pg in o.param_groups:
                pg["lr"] = a.lr * sched(step)
        y, xw, fw, spk = y.to(DEV, non_blocking=True), xw.to(DEV, non_blocking=True), fw.to(DEV, non_blocking=True), spk.to(DEV)
        y_hat = generate(G, E, xw, fw, spk)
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
            save()
        if step % a.eval_every == 0 and evals:
            G.eval()
            for name, x in evals:
                for k, st in enumerate(spks):
                    sf.write(f"{a.out}/samples/{step:06d}_{name}_{st['name']}.wav", convert(G, E, x, k, st), SR)
            G.train()
    save()
    print("stopped at step", step, flush=True)


if __name__ == "__main__":
    main()
