"""High precision tail for the two exponents that deviate from the prediction:
IG on ViT-B, with the gradient error at every path point, and Grad-CAM on
ResNet-50."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
from eaq import *; from zoo import *
rows = []
m, feat, kind = timm_model('ViT-B'); ex = Explainer(m, feat, kind); X, _ = inv2('ViT-B', range(100, 116)); ls = layers(m); sw = Swap(ls)
with torch.no_grad(): c = m(X).argmax(1)
def path(S=8):
    g = []
    for k in range(S):
        x = (X * (k + .5) / S).requires_grad_(True); g.append(torch.autograd.grad(m(x).gather(1, c[:, None]).sum(), x)[0].flatten(1))
    return torch.stack(g)
def igm(g): return (X.flatten(1) * g.mean(0)).reshape(X.shape).abs().sum(1).flatten(1).numpy()
g0 = path(); r0 = igm(g0)
for b in (16, 14, 12, 10, 8, 6):
    sw.set([b] * len(ls)); g = path(); sw.restore()
    for i, r in enumerate(compare(r0, igm(g))): rows.append(dict(net='ViT-B', map='IG', bits=b, img=i, point=-1, e2=r['pearson'] ** -2 - 1, w=np.nan))
    e = ((g - g0) ** 2).sum(2) / (g0 ** 2).sum(2); w = (g0 ** 2).sum(2)
    for k in range(8):
        for i in range(16): rows.append(dict(net='ViT-B', map='path', bits=b, img=i, point=k, e2=float(e[k, i]), w=float(w[k, i])))
    d = pd.DataFrame(rows); print(b, 'IG', d[(d.map == 'IG') & (d.bits == b)].e2.median() if False else np.median([x['e2'] for x in rows if x['map'] == 'IG' and x['bits'] == b]), 'points', [round(float(np.median([x['e2'] for x in rows if x['point'] == k and x['bits'] == b])), 6) for k in range(8)], flush=True)
print('norm of gradient by point', [float(np.median((g0 ** 2).sum(2)[k])) for k in range(8)])
m, feat, kind = timm_model('ResNet-50'); ex = Explainer(m, feat, kind); X, _ = inv2('ResNet-50', range(100, 132)); ls = layers(m); sw = Swap(ls)
with torch.no_grad(): c = m(X).argmax(1)
mp = lambda: {k: v.detach().numpy() for k, v in ex.maps(X, c).items()}; ref = mp()
for b in (14, 12, 10, 8):
    sw.set([b] * len(ls)); q = mp(); sw.restore()
    for k in ref:
        for i, r in enumerate(compare(ref[k], q[k])): rows.append(dict(net='ResNet-50', map=k, bits=b, img=i, point=-1, e2=r['pearson'] ** -2 - 1, w=np.nan))
        print(b, k, np.median([x['e2'] for x in rows if x['net'] == 'ResNet-50' and x['map'] == k and x['bits'] == b]), flush=True)
pd.DataFrame(rows).to_csv('../results/highbit.csv', index=False)
