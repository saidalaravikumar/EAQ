"""SynthShapes-32 (five independently trained networks, ground truth masks)
and CIFAR-10 (released checkpoint of the first submission)."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn, json
from eaq import *; from zoo import cifar; from model import SmallResNet
from dataset import make_dataset, normalise
rows, conf, sizes = [], [], {}
def synth(seed):
    torch.manual_seed(seed)
    X, Y, _ = make_dataset(3000, seed=1000 + seed); X, mu, sd = normalise(X)
    Xt, Yt, M = make_dataset(1000, seed=2000 + seed); Xt, _, _ = normalise(Xt, mu, sd)
    Xc, Yc, _ = make_dataset(64, seed=3000 + seed); Xc, _, _ = normalise(Xc, mu, sd)
    f = lambda a: torch.tensor(a).permute(0, 3, 1, 2); X, Xt, Xc, Y, Yt = f(X), f(Xt), f(Xc), torch.tensor(Y), torch.tensor(Yt)
    m = SmallResNet(6); o = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=5e-4); s = torch.optim.lr_scheduler.CosineAnnealingLR(o, 14)
    for ep in range(14):
        m.train(); p = torch.randperm(3000)
        for i in range(0, 3000, 64):
            o.zero_grad(); F.cross_entropy(m(X[p[i:i+64]]), Y[p[i:i+64]]).backward(); o.step()
        s.step()
    torch.save(m.state_dict(), f'../results/synth_seed{seed}.pt')
    return m.eval(), Xc, Xt, Yt, M
def deletion(m, x, c, h, steps=12):
    B, C, H, W = x.shape; h = torch.tensor(h).float()
    if h.shape[1] != H * W: k = int(h.shape[1] ** .5); h = F.interpolate(h.reshape(B, 1, k, k), (H, W), mode='bilinear', align_corners=False).flatten(1)
    od = h.argsort(1, descending=True); y = x.clone().flatten(2); ps = []
    with torch.no_grad():
        for t in range(steps + 1):
            ps.append(m(y.reshape(x.shape)).softmax(1).gather(1, c[:, None])[:, 0])
            if t < steps:
                a = od[:, t * H * W // steps:(t + 1) * H * W // steps]; y.scatter_(2, a[:, None].expand(-1, C, -1), 0.)
    p = torch.stack(ps, 1); return torch.trapezoid(p, dx=1 / steps, dim=1).numpy()
def study(name, seed, m, Xc, Xt, Yt, M=None, NE=200):
    m._feat = None; ex = Explainer(m, m.stage3, 'cnn'); ls = layers(m); sw = Swap(ls); n = np.array([w.numel() for w in sw.ref]); L = len(ls)
    pr = lambda: torch.cat([m(Xt[i:i+500]).argmax(1) for i in range(0, len(Xt), 500)])
    with torch.no_grad(): cc = m(Xc).argmax(1); pa = pr(); ce = pa[:NE]
    Xe = Xt[:NE]
    def mp():
        o = {k: v.detach().numpy() for k, v in ex.maps(Xe, ce).items()}
        o['IG'] = ex.ig(Xe, ce, 16).numpy(); o['Occlusion'] = ex.occ(Xe, ce, 4).numpy(); return o
    ref = mp()
    def loc(h, i):
        k = int(len(h) ** .5); h = F.interpolate(torch.tensor(h, dtype=torch.float)[None, None].reshape(1, 1, k, k), (32, 32), mode='bilinear' if k == 4 or k == 8 else 'nearest').numpy().ravel()
        g = M[i].ravel() > .5; t = np.zeros(1024, bool); t[np.argsort(-h, kind='stable')[:205]] = True
        return (t & g).sum() / (t | g).sum(), float(g[h.argmax()])
    def run(method, B, bits=None, ws=None):
        sw.custom(ws) if ws is not None else sw.set(bits)
        with torch.no_grad(): p = pr()
        q = mp(); c = dict(model=name, seed=seed, method=method, budget=B, acc=float((p == Yt).float().mean()), agree=float((p == pa).float().mean()))
        if bits is not None: c.update(bits=json.dumps([int(b) for b in bits]), size=float((n * np.array(bits)).sum() / n.sum()))
        conf.append(c)
        for k in ref:
            d = deletion(m, Xe, ce, q[k]) if M is not None else [np.nan] * NE
            for i, r in enumerate(compare(ref[k], q[k])):
                if M is not None: r['gt'], r['pg'] = loc(q[k][i], i)
                rows.append(dict(model=name, seed=seed, method=method, budget=B, map=k, img=i, deletion=d[i], **r))
        sw.restore()
    run('fp32', 32, [32] * L)
    for b in (12, 10, 8, 7, 6, 5, 4, 3, 2): run('uniform', b, [b] * L)
    for s in (.3, .5, .7, .8, .9): run('prune', s, ws=prune_weights(sw.ref, s))
    Bt = [(Xc[i:i+8], cc[i:i+8]) for i in range(0, 64, 8)]
    Om = explanation_trace(ex, ls, Bt); P = probe_gap(ex, sw, Xc[:32], cc[:32]); Q = quant_mse(sw.ref); fis, tay, rel = loss_sens(m, ls, Bt); low = {b: probe_gap(ex, sw, Xc[:32], cc[:32], b) for b in (2, 3, 4)}; T = eaq_tables(Om, Q, P, low=low); Tl = eaq_tables(Om, Q, P)
    four = np.array([4. ** -b for b in range(2, 9)])[None]
    for B in (3, 4, 5):
        for k, D in {'WeightMSE': n[:, None] * Q, 'Taylor': tay[:, None] * four, 'Fisher': fis[:, None] * Q, 'Relevance': rel[:, None] * four, 'EAQ': joint(T, B), 'EAQ-law': joint(Tl, B)}.items(): run(k, B, allocate(D, n, B))
        # allocation rule of the first submission: Taylor score, mean over layers
        b = B + .5 * (np.log2(tay) - np.log2(tay).mean()); b = np.clip(b, 2, 8)
        for _ in range(200):
            d = np.round(b).mean() - B
            if abs(d) < 1e-6: break
            b = np.clip(b - d, 2, 8)
        run('EAQ-v1', B, np.round(b).astype(int))
    pd.DataFrame(rows).to_csv('../results/small_img.csv', index=False); pd.DataFrame(conf).to_csv('../results/small_conf.csv', index=False)
    print(name, seed, 'done', conf[-1]['acc'], flush=True)
for s in range(5):
    m, Xc, Xt, Yt, M = synth(s); study('SynthShapes', s, m, Xc, Xt, Yt, M)
m = SmallResNet(10, (32, 64, 128)); m.load_state_dict(torch.load('cifar10_model.pt')); m.eval()
X, Y = cifar(); Xtr, _ = cifar(True); study('CIFAR-10', 0, m, Xtr[:64], X, Y)
