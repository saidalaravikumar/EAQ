"""Aggregates the per image CSV files into the tables of the paper."""
import json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
R = '../results/'; O = '../tables/'; os.makedirs(O, exist_ok=True)
V = [m for m in ('ResNet-18', 'ResNet-50', 'DeiT-S', 'ViT-B') if os.path.exists(R + f'{m}_conf.csv')]
def load(m, s):
    """EAQ rows come from run_eaq.py; the variant without measured low bit
    distortion (first pass of run_vision.py) is kept as 'EAQ-law'."""
    a = pd.read_csv(R + f'{m}_{s}.csv'); a.loc[a.method == 'EAQ', 'method'] = 'EAQ-law'; a = a[~a.method.isin(['EAQ-GradCAM', 'EAQ-Saliency', 'EAQ-smooth', 'EAQ-layermean'])]
    for t in ('eaq', 'target'):
        if os.path.exists(R + f'{m}_{t}_{s}.csv'): a = pd.concat([a, pd.read_csv(R + f'{m}_{t}_{s}.csv')])
    return a.reset_index(drop=True)
img = {m: load(m, 'img') for m in V}; conf = {m: load(m, 'conf') for m in V}
sm, sc = pd.read_csv(R + 'small_img.csv'), pd.read_csv(R + 'small_conf.csv')
img['CIFAR-10'] = sm[sm.model == 'CIFAR-10']; conf['CIFAR-10'] = sc[sc.model == 'CIFAR-10']
img['SynthShapes'] = sm[sm.model == 'SynthShapes'].assign(img=lambda d: d.seed * 1000 + d.img); conf['SynthShapes'] = sc[sc.model == 'SynthShapes']
for q in ('Qwen2.5-0.5B', 'Qwen2.5-1.5B'):
    if os.path.exists(R + f'{q}_conf.csv'): img[q] = pd.read_csv(R + f'{q}_img.csv'); conf[q] = pd.read_csv(R + f'{q}_conf.csv')
def boot(x, B=2000):
    r = np.random.default_rng(0); x = np.asarray(x); return np.percentile([x[r.integers(0, len(x), len(x))].mean() for _ in range(B)], [2.5, 97.5])
# ---------------------------------------------------------------- exponents
def exponent(d, k, bits=(6, 7, 8, 10), B=1000):
    g = d[(d.method == 'uniform') & (d['map'] == k) & d.budget.isin(bits)].copy()
    g['e2'] = g.pearson.clip(.05) ** -2 - 1; t = g.pivot_table(index='img', columns='budget', values='e2').dropna(); x = np.array(t.columns)
    f = lambda a: -np.polyfit(x, np.log2(np.median(a, 0)), 1)[0]; r = np.random.default_rng(0); a = t.values
    y = np.log2(np.median(a, 0)); p = np.polyfit(x, y, 1); r2 = 1 - ((y - np.polyval(p, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    bs = [f(a[r.integers(0, len(a), len(a))]) for _ in range(B)]; return f(a), np.percentile(bs, 2.5), np.percentile(bs, 97.5), r2
ex = {}
for m in img:
    for k in img[m]['map'].unique(): ex[m, k] = exponent(img[m], k, tuple(b for b in (6, 7, 8, 10) if b in img[m].budget.unique()))
print('EXPONENTS'); [print(k, *np.round(v, 3)) for k, v in ex.items()]
act = {'SynthShapes': 'ReLU', 'CIFAR-10': 'ReLU', 'ResNet-18': 'ReLU', 'ResNet-50': 'ReLU', 'DeiT-S': 'GELU', 'ViT-B': 'GELU', 'Qwen2.5-0.5B': 'SiLU', 'Qwen2.5-1.5B': 'SiLU'}
with open(O + 'exponents.tex', 'w') as f:
    for m in act:
        if m not in img: continue
        c = lambda k: f"{ex[m,k][0]:.2f} [{ex[m,k][1]:.2f}, {ex[m,k][2]:.2f}]" if (m, k) in ex else '--'
        third = 'GradxInput' if m.startswith('Q') else 'Grad-CAM'
        f.write(f"{m} & {act[m]} & {c('Saliency')} & {c('IG')} & {c(third)} & {c('Occlusion')}\\\\\n")
# --------------------------------------------------------------- main table
M = ['uniform', 'WeightMSE', 'Taylor', 'Fisher', 'Relevance', 'EAQ']; mean = lambda m, me, b, k, s='spearman': img[m].query('method==@me and budget==@b and map==@k')[s].mean()
print('\nMAIN')
for m in V + ['CIFAR-10', 'SynthShapes'] + [q for q in img if q.startswith('Q')]:
    for b in (3, 4, 5):
        for me in M:
            c = conf[m].query('method==@me and budget==@b')
            if len(c): print(m, b, me, *[f"{x}={c[x].mean():.3f}" for x in ('acc', 'agree', 'ppl', 'size') if x in c], *[f"{k}={mean(m, me, b, k):.3f}" for k in img[m]['map'].unique()])
# ------------------------------------------------------------- significance
print('\nPAIRED EAQ minus baseline'); P = []
for m in img:
    for b in (3, 4, 5):
        for base in ('uniform', 'WeightMSE', 'Taylor', 'Fisher', 'Relevance'):
            for k in img[m]['map'].unique():
                a = img[m].query('method=="EAQ" and budget==@b and map==@k').set_index('img').spearman; u = img[m].query('method==@base and budget==@b and map==@k').set_index('img').spearman
                if len(a) == 0 or len(u) == 0: continue
                d = (a - u).dropna(); lo, hi = boot(d); p = wilcoxon(d).pvalue if (d != 0).any() else 1.
                P.append(dict(model=m, budget=b, base=base, map=k, n=len(d), gain=d.mean(), lo=lo, hi=hi, p=p, win=(d > 0).mean()))
P = pd.DataFrame(P); o = P.p.sort_values().index; N = len(P); adj = np.maximum.accumulate([min(1, P.p[i] * (N - j)) for j, i in enumerate(o)]); P.loc[o, 'p_holm'] = adj
P.to_csv(O + 'paired.csv', index=False)
for base, g in P.groupby('base'):
    for k, h in g.groupby('map'): print(f"{base:10s} {k:10s} n={len(h):3d} better&sig {((h.gain>0)&(h.p_holm<.05)).sum():3d} worse&sig {((h.gain<0)&(h.p_holm<.05)).sum():3d} mean gain {h.gain.mean():+.3f}")
# ------------------------------------------------ score versus measured gap
print('\nLAYER RANKING: spearman of score*q(5) with measured e2 at 5 bit')
for m in V:
    z = np.load(R + f'{m}_sens.npz'); q = z['Q'][:, 3]
    for k in ('Saliency', 'Grad-CAM'):
        g = z['P_' + k]; S = {'Omega': z['Om_' + k] * q, 'Fisher': z['fis'] * q, 'Taylor': z['tay'], 'Relevance': z['rel'], 'WeightMSE': z['n'] * q}
        print(m, k, {a: round(spearmanr(g, s)[0], 2) for a, s in S.items()}, 'pred/meas sum', round((z['Om_' + k] * q).sum(), 4), round(g.sum(), 4), 'median ratio', round(np.median(z['Om_' + k] * q / g), 3))
