import time, torch, torch.nn as nn
torch.set_num_threads(4)
class CNX(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.dw = nn.Conv1d(d, d, 7, padding=3, groups=d); s.n = nn.LayerNorm(d)
        s.p1 = nn.Linear(d, h); s.p2 = nn.Linear(h, d)
    def forward(s, x):
        y = s.dw(x).transpose(1, 2)
        return x + s.p2(nn.functional.gelu(s.p1(s.n(y)))).transpose(1, 2)
class Net(nn.Module):
    def __init__(s, cin, d, h, L, nfft=1024, hop=256):
        super().__init__()
        s.pre = nn.Conv1d(cin, d, 7, padding=3)
        s.b = nn.Sequential(*[CNX(d, h) for _ in range(L)])
        s.out = nn.Linear(d, nfft + 2); s.nfft, s.hop = nfft, hop
    def forward(s, x):
        m, p = s.out(s.b(s.pre(x)).transpose(1, 2)).transpose(1, 2).chunk(2, 1)
        spec = torch.exp(m).clamp(max=1e2) * torch.exp(1j * p)
        return torch.istft(spec, s.nfft, s.hop, window=torch.hann_window(s.nfft), center=True)
for name, cin, d, h, L, frames, sr in [("Vocos 24k (pretrained size)", 100, 512, 1536, 8, 47, 24000),
                                       ("content+F0->mel net", 769, 384, 1152, 6, 47, 24000)]:
    g = Net(cin, d, h, L).eval()
    x = torch.randn(1, cin, frames)
    with torch.inference_mode():
        g(x); t = []
        for _ in range(7):
            a = time.perf_counter(); y = g(x); t.append(time.perf_counter() - a)
    t.sort(); dur = frames * 256 / sr
    print(f"{name} params={sum(p.numel() for p in g.parameters())/1e6:.1f}M audio={dur*1000:.0f}ms took={t[3]*1000:.1f}ms rtf={t[3]/dur:.3f}")
