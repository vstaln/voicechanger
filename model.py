import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 24000
SR_IN = 16000
HOP = 256
NFFT = 1024
NMELS = 100
CONTENT_DIM = 768
LOOKAHEAD = 1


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


def frame_times16(T, start16, device):
    return start16 + torch.arange(T, device=device, dtype=torch.float32) * (SR_IN * HOP / SR)


def align_content(content, T, start16):
    pos = ((frame_times16(T, start16, content.device) - 200.0) / 320.0).clamp(0, content.shape[-1] - 1)
    i0 = pos.floor().long()
    i1 = (i0 + 1).clamp(max=content.shape[-1] - 1)
    w = (pos - i0.float())[None, None, :]
    return content[..., i0] * (1 - w) + content[..., i1] * w


def frame_energy(x16, T, start16):
    win = NFFT * SR_IN // SR
    p = win // 2
    e = F.avg_pool1d(F.pad(x16[:, None] ** 2, (p, p)), win, stride=1)[:, 0]
    idx = frame_times16(T, start16, x16.device).round().long().clamp(0, e.shape[-1] - 1)
    return torch.log(e[:, idx] + 1e-7)[:, None]


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, hidden, scale):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, 7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(scale * torch.ones(dim))

    def forward(self, x):
        y = self.dwconv(F.pad(x, (6 - LOOKAHEAD, LOOKAHEAD))).transpose(1, 2)
        y = self.gamma * self.pwconv2(self.act(self.pwconv1(self.norm(y))))
        return x + y.transpose(1, 2)


class Backbone(nn.Module):
    def __init__(self, cin, dim=512, hidden=1536, layers=8):
        super().__init__()
        self.embed = nn.Conv1d(cin, dim, 7)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList([ConvNeXtBlock(dim, hidden, 1 / layers) for _ in range(layers)])
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        x = self.norm(self.embed(F.pad(x, (6 - LOOKAHEAD, LOOKAHEAD))).transpose(1, 2)).transpose(1, 2)
        for b in self.convnext:
            x = b(x)
        return self.final_layer_norm(x.transpose(1, 2))


class Head(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.out = nn.Linear(dim, NFFT + 2)
        self.register_buffer("window", torch.hann_window(NFFT), persistent=False)

    def forward(self, x):
        mag, p = self.out(x).transpose(1, 2).chunk(2, dim=1)
        mag = torch.exp(mag).clamp(max=1e2)
        spec = torch.complex(mag * torch.cos(p), mag * torch.sin(p))
        return torch.istft(spec, NFFT, HOP, NFFT, window=self.window, center=True)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone(NMELS + CONTENT_DIM + 1)
        self.head = Head()
        self.register_buffer("fbank", mel_fbank(), persistent=False)
        self.register_buffer("window", torch.hann_window(NFFT), persistent=False)
        self.register_buffer("noise", torch.randn(SR * 4, generator=torch.Generator().manual_seed(0)), persistent=False)

    def excitation(self, f0):
        T = f0.shape[1]
        f = f0.repeat_interleave(HOP, dim=1)[:, : (T - 1) * HOP]
        phase = torch.cumsum(2 * math.pi * f / SR, dim=1)
        k = torch.arange(1, 41, device=f0.device, dtype=f0.dtype)
        harm = (torch.sin(phase[..., None] * k) * (k * f[..., None] < SR / 2 - 500).to(f0.dtype) / k).sum(-1)
        voiced = (f > 0).to(f0.dtype)
        noise = self.noise.repeat(f.shape[1] // self.noise.shape[0] + 1)[: f.shape[1]][None]
        x = 0.15 * voiced * harm + (0.003 + 0.02 * (1 - voiced)) * noise
        mag = torch.stft(x, NFFT, HOP, NFFT, window=self.window, center=True, pad_mode="reflect", return_complex=True).abs()
        return torch.log((self.fbank.T @ mag).clamp(min=1e-7))

    def forward(self, content, f0, energy):
        x = torch.cat([self.excitation(f0), content, energy], dim=1)
        return self.head(self.backbone(x))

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


def f0_to_frames(f0_100, T):
    f0_100 = torch.as_tensor(f0_100, dtype=torch.float32).reshape(1, 1, -1)
    pos = (torch.arange(T, dtype=torch.float32) * (100.0 * HOP / SR)).clamp(0, f0_100.shape[-1] - 1)
    i0 = pos.floor().long()
    i1 = (i0 + 1).clamp(max=f0_100.shape[-1] - 1)
    a, b = f0_100[0, 0, i0], f0_100[0, 0, i1]
    w = pos - i0.float()
    both = (a > 0) & (b > 0)
    near = torch.where(w < 0.5, a, b)
    return torch.where(both, torch.exp(torch.log(a.clamp(min=1)) * (1 - w) + torch.log(b.clamp(min=1)) * w), near)
