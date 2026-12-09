import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 24000
HOP = 256
NFFT = 1024
NMELS = 100
ENC_BINS = 342
CONTENT_DIM = 256
UNITS = 100
PITCH_BINS = 360
SPK_DIM = 16
CENTS = 1997.3794084376191 + 20.0 * torch.arange(PITCH_BINS, dtype=torch.float32)
KERNEL = 7


def mel_fbank(sr=SR, n_fft=NFFT, n_mels=NMELS):
    hz2mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    freqs = torch.linspace(0, sr // 2, n_fft // 2 + 1)
    m = torch.linspace(hz2mel(0.0), hz2mel(sr / 2), n_mels + 2)
    f_pts = 700.0 * (10 ** (m / 2595.0) - 1.0)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.minimum(down, up), min=0.0)


def n_frames(n_samples):
    return n_samples // HOP + 1


def causal_spec(x):
    w = torch.hann_window(NFFT, device=x.device, dtype=x.dtype)
    s = torch.stft(F.pad(x, (NFFT, 0)), NFFT, HOP, NFFT, window=w, center=False, return_complex=True)
    return torch.log(s.abs()[:, :ENC_BINS] + 1e-5)


def causal_energy(x):
    e = F.avg_pool1d(F.pad(x[:, None] ** 2, (NFFT, 0)), NFFT, stride=HOP)[:, 0]
    return torch.log(e + 1e-7)[:, None, : x.shape[-1] // HOP + 1]


def f0_to_frames(f0_100, T):
    f0_100 = torch.as_tensor(f0_100, dtype=torch.float32).reshape(-1)
    pos = (torch.arange(T, dtype=torch.float32) * (100.0 * HOP / SR)).clamp(0, f0_100.shape[0] - 1)
    i0 = pos.floor().long()
    i1 = (i0 + 1).clamp(max=f0_100.shape[0] - 1)
    a, b = f0_100[i0], f0_100[i1]
    w = pos - i0.float()
    near = torch.where(w < 0.5, a, b)
    both = (a > 0) & (b > 0)
    return torch.where(both, torch.exp(torch.log(a.clamp(min=1)) * (1 - w) + torch.log(b.clamp(min=1)) * w), near)


def decode_pitch(logits, threshold=0.5):
    sal = torch.sigmoid(logits)
    peak = sal.argmax(1, keepdim=True)
    idx = (peak + torch.arange(-4, 5, device=logits.device)[None, :, None]).clamp(0, PITCH_BINS - 1)
    w = torch.gather(sal, 1, idx)
    cents = (w * CENTS.to(logits.device)[idx]).sum(1) / w.sum(1).clamp(min=1e-8)
    voiced = sal.max(1).values > threshold
    return torch.where(voiced, 10.0 * 2.0 ** (cents / 1200.0), torch.zeros_like(cents))


def pitch_target(f0, sigma=25.0):
    c = 1200.0 * torch.log2(f0.clamp(min=1.0) / 10.0)
    t = torch.exp(-((CENTS.to(f0.device)[None, :, None] - c[:, None, :]) ** 2) / (2 * sigma ** 2))
    return t * (f0 > 0)[:, None, :].to(t.dtype)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, hidden, scale):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, KERNEL, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(scale * torch.ones(dim))

    def forward(self, x, cache):
        xc = torch.cat([cache, x], -1)
        y = self.dwconv(xc).transpose(1, 2)
        y = self.gamma * self.pwconv2(self.act(self.pwconv1(self.norm(y))))
        return x + y.transpose(1, 2), xc[..., -(KERNEL - 1):]


class Backbone(nn.Module):
    def __init__(self, cin, dim, hidden, layers):
        super().__init__()
        self.embed = nn.Conv1d(cin, dim, KERNEL)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList([ConvNeXtBlock(dim, hidden, 1 / layers) for _ in range(layers)])
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def init_caches(self, B, device=None):
        return [torch.zeros(B, self.embed.in_channels, KERNEL - 1, device=device)] + [
            torch.zeros(B, self.embed.out_channels, KERNEL - 1, device=device) for _ in self.convnext]

    def forward(self, x, caches=None):
        caches = caches if caches is not None else self.init_caches(x.shape[0], x.device)
        xc = torch.cat([caches[0], x], -1)
        new = [xc[..., -(KERNEL - 1):]]
        x = self.norm(self.embed(xc).transpose(1, 2)).transpose(1, 2)
        for b, c in zip(self.convnext, caches[1:]):
            x, nc = b(x, c)
            new.append(nc)
        return self.final_layer_norm(x.transpose(1, 2)), new


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.content = Backbone(ENC_BINS, CONTENT_DIM, 768, 8)
        self.unit_head = nn.Linear(CONTENT_DIM, UNITS)
        self.pitch = Backbone(ENC_BINS, 192, 576, 6)
        self.pitch_head = nn.Linear(192, PITCH_BINS)

    def init_caches(self, B, device=None):
        return self.content.init_caches(B, device) + self.pitch.init_caches(B, device)

    def forward(self, spec, caches=None):
        n = len(self.content.convnext) + 1
        cc, pc = (caches[:n], caches[n:]) if caches is not None else (None, None)
        h, cc = self.content(spec, cc)
        p, pc = self.pitch(spec, pc)
        return h.transpose(1, 2), self.unit_head(h).transpose(1, 2), self.pitch_head(p).transpose(1, 2), cc + pc


class Head(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.out = nn.Linear(dim, NFFT + 2)
        self.register_buffer("window", torch.hann_window(NFFT), persistent=False)

    def spectrum(self, x):
        mag, p = self.out(x).transpose(1, 2).chunk(2, dim=1)
        mag = torch.exp(mag).clamp(max=1e2)
        return mag * torch.cos(p), mag * torch.sin(p)

    def forward(self, x):
        re, im = self.spectrum(x)
        return torch.istft(torch.complex(re, im), NFFT, HOP, NFFT, window=self.window, center=True)


class Generator(nn.Module):
    def __init__(self, n_spk=1):
        super().__init__()
        self.spk = nn.Embedding(n_spk, SPK_DIM)
        self.backbone = Backbone(NMELS + CONTENT_DIM + 1 + SPK_DIM, 512, 1536, 8)
        self.head = Head()
        self.register_buffer("fbank", mel_fbank(), persistent=False)

    def excitation(self, f0):
        k = torch.arange(1, 41, device=f0.device, dtype=f0.dtype)
        b = torch.arange(NFFT // 2 + 1, device=f0.device, dtype=f0.dtype)
        hk = f0[..., None] * k * (NFFT / SR)
        d = b - hk[..., None]
        lobe = (0.5 * torch.sinc(d) + 0.25 * torch.sinc(d - 1) + 0.25 * torch.sinc(d + 1)).abs()
        amp = (0.15 / k) * ((k * f0[..., None]) < (SR / 2 - 500)).to(f0.dtype)
        harm = (NFFT / 2) * (amp[..., None] * lobe * (d.abs() < 2).to(f0.dtype)).sum(-2)
        voiced = (f0 > 0).to(f0.dtype)[..., None]
        noise = (0.003 + 0.02 * (1 - voiced)) * math.sqrt(3 * NFFT / 8)
        mag = torch.sqrt(harm ** 2 + noise ** 2)
        return torch.log((mag @ self.fbank).clamp(min=1e-7)).transpose(1, 2)

    def voice(self, weights):
        w = torch.as_tensor(weights, dtype=self.spk.weight.dtype, device=self.spk.weight.device)
        return (w if w.dim() == 2 else w[None]) @ self.spk.weight

    def features(self, content, f0, energy, spk):
        return torch.cat([self.excitation(f0), content, energy, spk[..., None].expand(-1, -1, content.shape[-1])], dim=1)

    def forward(self, content, f0, energy, spk, caches=None):
        h, caches = self.backbone(self.features(content, f0, energy, spk), caches)
        return h, caches

    def synth(self, content, f0, energy, spk):
        return self.head(self(content, f0, energy, spk)[0])

    @torch.no_grad()
    def load_vocos(self, state):
        own = self.state_dict()
        for k, v in state.items():
            if k.startswith(("backbone.", "head.out.")) and k in own:
                if k == "backbone.embed.weight":
                    own[k].zero_()
                    own[k][:, :NMELS] = v
                else:
                    own[k].copy_(v)
