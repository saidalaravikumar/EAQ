"""ImageNetV2 study (ResNet-18/50, DeiT-S, ViT-B): uniform sweep, pruning,
size matched allocation.  Writes per image rows; nothing is aggregated here."""
import sys, time, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
from eaq import *; from zoo import *
name = sys.argv[1]; big = name in ('ViT-B',); torch.manual_seed(0); T0 = time.time()
m, feat, kind = timm_model(name); ex = Explainer(m, feat, kind); relu = kind == 'cnn'
NE, NI, NA = 128, 32, 1000
Xc, _ = inv2(name, range(9000, 9064)); Xa, Ya = inv2(name, range(1000, 1000 + NA)); Xe, _ = inv2(name, range(100, 100 + NE))
def pred(X, bs=50):
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        return torch.cat([m(X[i:i+bs]).float().argmax(1) for i in range(0, len(X), bs)])
with torch.no_grad(): cc = m(Xc).argmax(1); ce = m(Xe).argmax(1)
ls = layers(m); sw = Swap(ls); n = np.array([w.numel() for w in sw.ref]); L = len(ls)
def allmaps():
    o = {}
    for i in range(0, NE, 16):
        for k, v in ex.maps(Xe[i:i+16], ce[i:i+16]).items(): o.setdefault(k, []).append(v.detach().numpy())
    o = {k: np.concatenate(v) for k, v in o.items()}
    o['IG'] = np.concatenate([ex.ig(Xe[i:i+16], ce[i:i+16]).numpy() for i in range(0, NI, 16)])
    return o
ref = allmaps(); pa = pred(Xa); rows, conf = [], []
flips = {}
if relu:       # sign disagreement of ReLU inputs against the reference network
    acts = [a for a in m.modules() if isinstance(a, torch.nn.ReLU)]; store = {}
    for i, a in enumerate(acts): a.register_forward_hook(lambda mod, inp, out, i=i: store.__setitem__(i, inp[0].detach() > 0))
    def signs():
        store.clear()
        with torch.no_grad(): m(Xc[:8])
        return dict(store)
    s0 = signs()
def run(method, B, bits=None, ws=None, extra={}):
    t = time.time()
    if ws is not None: sw.custom(ws)
    elif bits is not None: sw.set(bits)
    p = pred(Xa); q = allmaps()
    c = dict(model=name, method=method, budget=B, acc=float((p == Ya).float().mean()), agree=float((p == pa).float().mean()), **extra)
    if bits is not None: c.update(bits=json.dumps([int(b) for b in bits]), size=float((n * np.array(bits)).sum() / n.sum()), mean_layer=float(np.mean(bits)))
    if relu:
        s = signs(); c['flip'] = float(sum((s[i] != s0[i]).sum() for i in s0) / sum(s0[i].numel() for i in s0))
    conf.append(c)
    for k in ref:
        for i, r in enumerate(compare(ref[k], q[k])): rows.append(dict(model=name, method=method, budget=B, map=k, img=i, **r))
    sw.restore(); g = lambda k: np.nanmean([r['spearman'] for r in rows[-(2*NE+NI):] if r['map'] == k])
    print(f"{time.time()-T0:6.0f}s {method} {B} acc {c['acc']:.3f} size {c.get('size', 0):.2f} " + ' '.join(f'{k} {g(k):.3f}' for k in ref), flush=True)
    pd.DataFrame(rows).to_csv(f'../results/{name}_img.csv', index=False); pd.DataFrame(conf).to_csv(f'../results/{name}_conf.csv', index=False)
run('fp32', 32, [32] * L)
for b in (10, 8, 7, 6, 5, 4, 3) + (() if big else (2,)): run('uniform', b, [b] * L)
# ------------------------------------------------------------- sensitivities
tm = {}; bits = list(range(2, 9)); t = time.time()
Bt = [(Xc[i:i+4], cc[i:i+4]) for i in range(0, 32, 4)]
Om = explanation_trace(ex, ls, Bt); tm['trace_s'] = time.time() - t; t = time.time()
P = probe_gap(ex, sw, Xc[:16], cc[:16]); tm['probe_s'] = time.time() - t; t = time.time()
Q = quant_mse(sw.ref, bits); tm['mse_s'] = time.time() - t; t = time.time()
fis, tay, rel = loss_sens(m, ls, Bt); tm['loss_s'] = time.time() - t
T = eaq_tables(Om, Q, P if relu else None); t = time.time(); allocate(joint(T, 4), n, 4); tm['alloc_s'] = time.time() - t
four = np.array([4. ** -b for b in bits])[None]
np.savez(f'../results/{name}_sens.npz', n=n, Q=Q, fis=fis, tay=tay, rel=rel, names=[a for a, _ in ls], **{'Om_' + k: v for k, v in Om.items()}, **{'P_' + k: v for k, v in P.items()})
json.dump(tm, open(f'../results/{name}_time.json', 'w')); print(tm, flush=True)
for B in (3, 4, 5):
    C = {'Taylor': tay[:, None] * four, 'Fisher': fis[:, None] * Q, 'Relevance': rel[:, None] * four, 'EAQ': joint(T, B)}
    if not big: C['WeightMSE'] = n[:, None] * Q
    if name in ('ResNet-18', 'DeiT-S'):
        C['EAQ-GradCAM'] = T['Grad-CAM']; C['EAQ-Saliency'] = T['Saliency']
        if relu: C['EAQ-smooth'] = joint(eaq_tables(Om, Q), B)
    for k, D in C.items(): run(k, B, allocate(D, n, B))
    if name == 'ResNet-18':                                    # layer count constraint of the first submission
        run('EAQ-layermean', B, allocate(joint(T, B), np.ones(L), B))
if not big:
    for s in (.3, .5, .7, .9): run('prune', s, ws=prune_weights(sw.ref, s))
print('DONE', time.time() - T0)
