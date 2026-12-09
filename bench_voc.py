import time, torch, torch.nn as nn
torch.set_num_threads(4)
class RB(nn.Module):
    def __init__(s, c, k, ds):
        super().__init__()
        s.c1 = nn.ModuleList([nn.Conv1d(c, c, k, dilation=d, padding=d * (k - 1) // 2) for d in ds])
        s.c2 = nn.ModuleList([nn.Conv1d(c, c, k, padding=(k - 1) // 2) for _ in ds])
    def forward(s, x):
        for a, b in zip(s.c1, s.c2):
            x = x + b(torch.nn.functional.leaky_relu(a(torch.nn.functional.leaky_relu(x, .1)), .1))
        return x
class G(nn.Module):
    def __init__(s, ch, rates, ks=(3, 7, 11)):
        super().__init__()
        s.pre = nn.Conv1d(768, ch, 7, padding=3)
        s.ups, s.rbs = nn.ModuleList(), nn.ModuleList()
        for i, r in enumerate(rates):
            ci, co = ch >> i, ch >> (i + 1)
            s.ups.append(nn.ConvTranspose1d(ci, co, 2 * r, r, padding=r // 2 + r % 2, output_padding=r % 2))
            s.rbs.append(nn.ModuleList([RB(co, k, (1, 3, 5)) for k in ks]))
        s.post = nn.Conv1d(co, 1, 7, padding=3)
    def forward(s, x):
        x = s.pre(x)
        for u, rbs in zip(s.ups, s.rbs):
            x = u(torch.nn.functional.leaky_relu(x, .1))
            x = sum(rb(x) for rb in rbs) / len(rbs)
        return torch.tanh(s.post(x))
cfgs = [("RVC-v2 40k  ch512", 512, (10, 10, 2, 2), 100, 40000),
        ("HiFiGAN 24k ch512", 512, (8, 5, 3, 2), 100, 24000),
        ("small 24k   ch256", 256, (8, 5, 3, 2), 100, 24000),
        ("tiny 24k    ch128", 128, (8, 5, 3, 2), 100, 24000),
        ("tiny 16k    ch128", 128, (8, 5, 2, 2), 100, 16000)]
for name, ch, rates, fps, sr in cfgs:
    g = G(ch, rates).eval()
    n = sum(p.numel() for p in g.parameters()) / 1e6
    x = torch.randn(1, 768, fps // 2)
    with torch.inference_mode():
        g(x); t = []
        for _ in range(5):
            a = time.perf_counter(); y = g(x); t.append(time.perf_counter() - a)
    t.sort()
    print(f"{name} params={n:.1f}M out={y.shape[-1]/sr*1000:.0f}ms audio  took={t[2]*1000:.0f}ms  rtf={t[2]/(y.shape[-1]/sr):.2f}", flush=True)
