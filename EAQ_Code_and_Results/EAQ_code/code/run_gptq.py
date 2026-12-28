"""Bit allocation combined with (i) second order rounding (GPTQ) and (ii) 8 bit
activations, on a vision transformer."""
import sys, time, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from eaq import *; from zoo import *
name = sys.argv[1]; torch.manual_seed(0); T0 = time.time()
m, feat, kind = timm_model(name); ex = Explainer(m, feat, kind); NE, NA = 64, 1000
Xc, _ = inv2(name, range(9000, 9032)); Xa, Ya = inv2(name, range(1000, 1000 + NA)); Xe, _ = inv2(name, range(100, 100 + NE))
with torch.no_grad(): ce = m(Xe).argmax(1)
ls = layers(m); sw = Swap(ls); z = np.load(f'../results/{name}_sens.npz'); n = z['n']; Q = z['Q']
w = np.load(f'../results/{name}_probe.npz'); KS = ('Saliency', 'Grad-CAM')
T = eaq_tables({k: z['Om_' + k] for k in KS}, Q, low={b: {k: w[f'{k}_{b}'] for k in KS} for b in (2, 3, 4)})
# ---- calibration statistics: input second moment and range of every layer
H, lo, hi = {}, {}, {}
def st(l):
    def f(mod, i):
        x = i[0].detach().float(); lo[l] = min(lo.get(l, 0), float(x.min())); hi[l] = max(hi.get(l, 0), float(x.max()))
        if isinstance(mod, nn.Linear): x = x.reshape(-1, x.shape[-1]); H[l] = H.get(l, 0) + x.T @ x / 1e3
    return f
hs = [a.register_forward_pre_hook(st(l)) for l, (_, a) in enumerate(ls)]
with torch.no_grad():
    for i in range(0, 32, 8): m(Xc[i:i+8])
[h.remove() for h in hs]
def gptq(w, H, b, block=64):
    """column wise optimal brain rounding with a fixed scale per output row."""
    q = max(2 ** (b - 1) - 1, 1); W = w.clone().double(); s = (W.abs().amax(1, keepdim=True) / q).clamp_min(1e-12); H = H.clone().double(); d = H.shape[0]
    dead = H.diag() == 0; H[dead, dead] = 1; W[:, dead] = 0; H += .01 * H.diag().mean() * torch.eye(d, dtype=torch.double)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True); O = torch.zeros_like(W)
    for a in range(0, d, block):
        e = min(a + block, d); Err = torch.zeros(W.shape[0], e - a, dtype=torch.double)
        for j in range(a, e):
            v = torch.clamp(torch.round(W[:, j:j+1] / s), -q - 1, q) * s; O[:, j:j+1] = v
            er = (W[:, j:j+1] - v) / U[j, j]; W[:, j:e] -= er @ U[j:j+1, j:e]; Err[:, j-a] = er[:, 0]
        W[:, e:] -= Err @ U[a:e, e:]
    return O.float()
cache = {}
def gp(l, b):
    if (l, b) not in cache: cache[l, b] = gptq(sw.ref[l], H[l], b) if l in H else fake_quant(sw.ref[l], b)
    return cache[l, b]
act = [False]
def aq(l):
    s = max((hi[l] - lo[l]) / 255, 1e-12); zp = round(-lo[l] / s)
    def f(mod, i):
        if not act[0]: return
        x = i[0]; v = (torch.clamp(torch.round(x / s) + zp, 0, 255) - zp) * s; return (x + (v - x).detach(),)
    return f
for l, (_, a) in enumerate(ls): a.register_forward_pre_hook(aq(l))
def allm():
    o = {}
    for i in range(0, NE, 16):
        for k, v in ex.maps(Xe[i:i+16], ce[i:i+16]).items(): o.setdefault(k, []).append(v.detach().numpy())
    return {k: np.concatenate(v) for k, v in o.items()}
def pred():
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16): return torch.cat([m(Xa[i:i+50]).float().argmax(1) for i in range(0, NA, 50)])
ref = allm(); rows = []; conf = []
def run(alloc, rnd, a8, B, bits):
    if rnd == 'GPTQ': sw.custom([gp(l, int(b)) for l, b in enumerate(bits)])
    else: sw.set(bits)
    act[0] = a8; q = allm(); acc = float((pred() == Ya).float().mean()); act[0] = False; sw.restore()
    conf.append(dict(model=name, alloc=alloc, rounding=rnd, a8=a8, budget=B, acc=acc))
    for k in ref:
        for i, r in enumerate(compare(ref[k], q[k])): rows.append(dict(model=name, alloc=alloc, rounding=rnd, a8=a8, budget=B, map=k, img=i, **r))
    print(f'{time.time()-T0:.0f}s', alloc, rnd, a8, B, round(acc, 3), {k: round(float(np.nanmean([r['spearman'] for r in rows[-2*NE:] if r['map'] == k])), 3) for k in ref}, flush=True)
    pd.DataFrame(rows).to_csv(f'../results/{name}_gptq_img.csv', index=False); pd.DataFrame(conf).to_csv(f'../results/{name}_gptq_conf.csv', index=False)
for B in (4, 3):
    A = {'uniform': [B] * len(ls), 'Fisher': allocate(z['fis'][:, None] * Q, n, B), 'EAQ': allocate(joint(T, B), n, B)}
    for rnd, a8 in (('nearest', False), ('GPTQ', False), ('nearest', True), ('GPTQ', True)):
        for k, b in A.items(): run(k, rnd, a8, B, b)
