"""LaTeX bodies for the tables; everything is computed from the CSV files."""
import io, contextlib, json, numpy as np, pandas as pd, os
with contextlib.redirect_stdout(io.StringIO()): from make_tables import img, conf, ex, P, act, O, R
M = ['uniform', 'WeightMSE', 'Taylor', 'Fisher', 'Relevance', 'EAQ']; V = ['ResNet-18', 'ResNet-50', 'DeiT-S', 'ViT-B']
def val(m, me, b, k): d = img[m]; d = d[(d.method == me) & (d.budget == b) & (d['map'] == k)].spearman; return d.mean() if len(d) else np.nan
def row(v):
    v = np.array(v, float); s = np.round(v, 3); top = np.nanmax(s); return ' & '.join('n/a' if np.isnan(x) else (f'\\textbf{{{x:.3f}}}' if x == top else f'{x:.3f}') for x in s)
with open(O + 'main.tex', 'w') as f:
    for m in V:
        for i, b in enumerate((3, 4, 5)): f.write((f'\\multirow{{3}}{{*}}{{{m}}}' if i == 0 else '') + f' & {b} & ' + row([val(m, me, b, 'Saliency') for me in M]) + ' & ' + row([val(m, me, b, 'Grad-CAM') for me in M]) + '\\\\\n')
        if m != V[-1]: f.write('\\midrule\n')
acc = lambda m, me, b: conf[m][(conf[m].method == me) & (conf[m].budget == b)].acc.mean() * 100
with open(O + 'acc.tex', 'w') as f:
    for m in V:
        for i, b in enumerate((4, 5)):
            v = [acc(m, me, b) for me in ('uniform', 'Taylor', 'Fisher', 'Relevance', 'EAQ')]; t = np.nanmax(np.round(v, 1)); f.write((f"\\multirow{{2}}{{*}}{{{m} ({acc(m, 'fp32', 32):.1f})}}" if i == 0 else '') + f' & {b} & ' + ' & '.join(f'\\textbf{{{x:.1f}}}' if round(x, 1) == t else f'{x:.1f}' for x in v) + '\\\\\n')
# wins and losses after Holm correction (all comparisons)
nm = {'uniform': 'Uniform', 'WeightMSE': 'Weight error', 'Taylor': 'Taylor', 'Fisher': 'Fisher', 'Relevance': 'Relevance'}
with open(O + 'wins.tex', 'w') as f:
    for b in nm:
        c = []
        for ks in (['Saliency'], ['Grad-CAM', 'GradxInput'], ['IG', 'Occlusion']):
            h = P[(P.base == b) & P['map'].isin(ks)]; c.append(f"{((h.gain > 0) & (h.p_holm < .05)).sum()} / {((h.gain < 0) & (h.p_holm < .05)).sum()} / {len(h)} & ${h.gain.mean():+.3f}$")
        f.write(f'{nm[b]} & ' + ' & '.join(c) + '\\\\\n')
print('N tests', len(P)); print(open(O + 'wins.tex').read()); print(open(O + 'main.tex').read()); print(open(O + 'acc.tex').read()); print(open(O + 'exponents.tex').read())
# budget: layer mean rule of the first submission
c = conf['SynthShapes']; v = c[c.method == 'EAQ-v1'].groupby('budget')[['size', 'acc']].mean(); print('v1 synth', v)
print('v1 cifar', conf['CIFAR-10'][conf['CIFAR-10'].method == 'EAQ-v1'][['budget', 'size', 'acc']]); print(conf['ResNet-18'][conf['ResNet-18'].method == 'EAQ-layermean'][['budget', 'size', 'acc']])
for m in ('SynthShapes', 'CIFAR-10'):
    print(m); d = img[m]; print(d[d.method.isin(['uniform', 'EAQ', 'EAQ-v1', 'EAQ-law']) & d.budget.isin([3, 4, 5])].groupby(['budget', 'method', 'map']).spearman.mean().unstack().round(3)); print(conf[m][conf[m].method.isin(['fp32', 'uniform', 'EAQ', 'EAQ-v1', 'EAQ-law'])].groupby(['method', 'budget'])[['acc', 'size']].mean().round(4))
d = img['SynthShapes']; g = d.groupby(['method', 'budget', 'map', 'seed']).gt.mean().groupby(['method', 'budget', 'map']).agg(['mean', 'std']); print(g.loc[(['fp32', 'uniform', 'EAQ', 'prune'], slice(None), ['Grad-CAM', 'Saliency'])].round(3).to_string())
