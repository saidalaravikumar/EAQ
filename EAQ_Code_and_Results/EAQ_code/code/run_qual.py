"""Maps for the qualitative figure (three images fixed in advance) and clean
wall clock timing of the EAQ measurements."""
import json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, torch
from eaq import *; from zoo import *
out, tm = {}, {}
for name in ('ResNet-50', 'ViT-B', 'ResNet-18', 'DeiT-S'):
    m, feat, kind = timm_model(name); ex = Explainer(m, feat, kind); ls = layers(m); sw = Swap(ls); z = np.load(f'../results/{name}_sens.npz'); n = z['n']
    Xc, _ = inv2(name, range(9000, 9032))
    with torch.no_grad(): cc = m(Xc).argmax(1)
    t = time.time(); explanation_trace(ex, ls, [(Xc[i:i+4], cc[i:i+4]) for i in range(0, 32, 4)]); a = time.time() - t
    t = time.time(); [probe_gap(ex, sw, Xc[:16], cc[:16], v) for v in ((2, 3, 4, 5) if kind == 'cnn' else (2, 3, 4))]; b = time.time() - t
    t = time.time(); Q = quant_mse(sw.ref); c = time.time() - t
    KS = ('Saliency', 'Grad-CAM'); w = np.load(f'../results/{name}_probe.npz')
    T = eaq_tables({k: z['Om_' + k] for k in KS}, Q, {k: z['P_' + k] for k in KS} if kind == 'cnn' else None, low={v: {k: w[f'{k}_{v}'] for k in KS} for v in (2, 3, 4)})
    t = time.time(); bits = allocate(joint(T, 4), n, 4); d = time.time() - t; tm[name] = dict(trace=a, probe=b, mse=c, solve=d, layers=len(ls), params=int(n.sum())); print(name, tm[name], flush=True)
    if name in ('ResNet-50', 'ViT-B'):
        X, _ = inv2(name, [110, 115, 169])
        with torch.no_grad(): ce = m(X).argmax(1)
        out[name + '_x'] = X.numpy()
        for tag, bb in (('fp', [32] * len(ls)), ('uni', [4] * len(ls)), ('eaq', bits)):
            sw.set(bb); q = ex.maps(X, ce); sw.restore()
            for k in q: out[f'{name}_{tag}_{k}'] = q[k].detach().numpy()
np.savez_compressed('../results/qual.npz', **out); json.dump(tm, open('../results/timing.json', 'w'))
