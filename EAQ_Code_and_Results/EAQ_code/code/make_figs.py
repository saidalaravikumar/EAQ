import json, os, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.ticker as mt
from figstyle import *
R = '../results/'; O = '../figs/'
has = lambda m: os.path.exists(R + f'{m}_conf.csv')
sm = pd.read_csv(R + 'small_img.csv')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): from make_tables import img as IMG, conf as CONF
D = {m: IMG[m] for m in ('ResNet-18', 'ResNet-50', 'DeiT-S', 'ViT-B', 'Qwen2.5-0.5B', 'Qwen2.5-1.5B') if has(m)}; D['CIFAR-10'] = sm[sm.model == 'CIFAR-10']
def logax(a): a.set_yscale('log'); a.yaxis.set_major_locator(mt.LogLocator(numticks=7)); a.yaxis.set_minor_locator(mt.NullLocator())
def top_legend(f, a, n, y=1.0): h, l = a.get_legend_handles_labels(); f.legend(h, l, loc='upper center', ncol=n, bbox_to_anchor=(.5, y), handlelength=2.6, columnspacing=1.6)
# ------------------------------------------------ Figure 2: smooth part and flips
s = pd.read_csv(R + 'split.csv'); fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.25))
for a, m, t in zip(ax, ('ResNet-18', 'ResNet-50', 'Chain-7 CIFAR-10'), ('(a) ResNet-18', '(b) ResNet-50', '(c) Plain chain network, CIFAR-10')):
    g = s[s.model == m].groupby('bits')[['total', 'smooth', 'flip']].median(); b = g.index.values
    a.plot(b, g.total, 'o-', color='#8c8c8c', label='Total', ms=8, mfc='none', mew=1.1, lw=2.6); a.plot(b, g.flip, 's--', color='#D55E00', label='Activation flips'); a.plot(b, g.smooth, '^-', color='#009E73', label='Fixed activation pattern')
    a.plot(b, g.smooth[8] * 4. ** (8 - b), ':', color='k', lw=1, label=r'slope $4^{-b}$'); a.plot(b, g.flip[8] * 2. ** (8 - b), '-.', color='k', lw=.8, label=r'slope $2^{-b}$')
    logax(a); a.set_xlabel('Bit width $b$'); a.set_title(t, y=-.42); a.invert_xaxis(); a.set_xticks([12, 10, 8, 7, 6, 5, 4, 3])
ax[0].set_ylabel('Relative gradient error energy'); top_legend(fig, ax[0], 5); fig.subplots_adjust(left=.075, right=.995, top=.89, bottom=.27, wspace=.2); fig.savefig(O + 'Figure_2.pdf'); plt.close(fig)
# ------------------------------------------------ Figure 3: laws on all networks
ms = [m for m in ('CIFAR-10', 'ResNet-50', 'DeiT-S', 'ViT-B') if m in D] + [m for m in ('Qwen2.5-1.5B',) if m in D]
nm = {'CIFAR-10': 'Small ResNet (ReLU)', 'ResNet-50': 'ResNet-50 (ReLU)', 'DeiT-S': 'DeiT-S (GELU)', 'ViT-B': 'ViT-B (GELU)', 'Qwen2.5-1.5B': 'Qwen2.5-1.5B (SiLU)'}
fig, ax = plt.subplots(1, len(ms), figsize=(7.16, 2.15)); H = {}
for i, (a, m) in enumerate(zip(ax, ms)):
    u = D[m].query('method=="uniform"').assign(e2=lambda d: d.pearson.clip(.05) ** -2 - 1)
    for k in ('Saliency', 'IG', 'Grad-CAM', 'Occlusion', 'GradxInput'):
        g = u[u['map'] == k].groupby('budget').e2.median(); g = g[(g.index >= 4) & (g.index <= 10)]
        if len(g): l, = a.plot(g.index, g.values, **st(k)); H[l.get_label()] = l
    a.plot([10, 7], [2e-5, 2e-5 * 64], 'k:', lw=1); a.text(8.3, 1.1e-4, '$4^{-b}$', fontsize=7, ha='left', va='top')
    logax(a); a.set_ylim(8e-6, 20); a.set_xlabel('Bit width $b$'); a.set_title(f'({"abcde"[i]}) {nm[m]}', y=-.44, fontsize=7.5); a.invert_xaxis(); a.set_xticks([10, 8, 6, 4])
    if i: a.set_yticklabels([])
ax[0].set_ylabel('Median distortion $e^2=F^{-2}-1$'); fig.legend(H.values(), H.keys(), loc='upper center', ncol=5, handlelength=2.6); fig.subplots_adjust(left=.075, right=.995, top=.89, bottom=.28, wspace=.09); fig.savefig(O + 'Figure_3.pdf'); plt.close(fig)
# ------------------------------------------------ Figure 4: IG path points
d = pd.read_csv(R + 'igsteps.csv'); d['e2'] = d.pearson.clip(.05) ** -2 - 1; t = d.groupby(['steps', 'bits']).e2.median().unstack()
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.95)); b = np.array(t.columns, float)
for n, c, mk in ((1, '#D55E00', 'o'), (4, '#0072B2', 's'), (32, '#009E73', '^')): ax[0].plot(b, t.loc[n], marker=mk, color=c, label=f'$n={n}$')
logax(ax[0]); ax[0].invert_xaxis(); ax[0].set_xlabel('Bit width $b$'); ax[0].set_ylabel('Median $e^2$'); ax[0].legend(loc='upper left', handlelength=1.6)
r = np.random.default_rng(0); y, lo, hi = [], [], []
for n in t.index:
    a = d[d.steps == n].pivot(index='img', columns='bits', values='e2').values; f = lambda q: -np.polyfit(b, np.log2(np.median(q, 0)), 1)[0]; bs = [f(a[r.integers(0, len(a), len(a))]) for _ in range(1000)]; y.append(f(a)); lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
print('IG exponents', dict(zip(t.index, np.round(list(zip(y, lo, hi)), 2).tolist())))
ax[1].errorbar(t.index, y, [np.maximum(np.subtract(y, lo), 0), np.maximum(np.subtract(hi, y), 0)], marker='o', color='#0072B2', capsize=2, lw=1.3); ax[1].set_xscale('log', base=2); ax[1].set_xticks(t.index, t.index); ax[1].axhline(1, ls=':', color='k', lw=.9); ax[1].axhline(2, ls=':', color='k', lw=.9); ax[1].set_ylim(.8, 2.1); ax[1].set_yticks([1, 1.5, 2]); ax[1].set_xlabel('Path points $n$'); ax[1].set_ylabel('Fitted exponent')
fig.tight_layout(pad=.3, w_pad=.8); fig.savefig(O + 'Figure_4.pdf'); plt.close(fig)
# ------------------------------------------------ Figure 5: predicted versus measured
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.2))
P = [('ResNet-50' if has('ResNet-50') else 'ResNet-18', 'Grad-CAM', 'Grad-CAM'), ('ViT-B' if os.path.exists(R + 'ViT-B_sens.npz') else 'DeiT-S', 'Saliency', 'saliency'), ('ResNet-50' if has('ResNet-50') else 'ResNet-18', 'Saliency', 'saliency')]
for i, (a, (m, k, kk)) in enumerate(zip(ax, P)):
    z = np.load(R + f'{m}_sens.npz'); g = z['P_' + k]; p = z['Om_' + k] * z['Q'][:, 3]; v = (g > 0) & (p > 0); g, p = g[v], p[v]
    a.loglog(p, g, 'o', color=C[k], ms=3.5, mec='none', alpha=.85); l = [min(p.min(), g.min()) * .6, max(p.max(), g.max()) * 1.6]; a.plot(l, l, 'k--', lw=.9); a.set_xlim(l); a.set_ylim(l)
    for x in (a.xaxis, a.yaxis): x.set_major_locator(mt.LogLocator(numticks=5)); x.set_minor_locator(mt.NullLocator())
    a.set_xlabel(r'Predicted by trace, $\Omega_l\,q_l(5)$'); a.set_title(f'({"abc"[i]}) {m}, {kk}', y=-.46)
ax[0].set_ylabel('Measured $e^2$, one layer at 5 bits'); fig.subplots_adjust(left=.075, right=.995, top=.97, bottom=.29, wspace=.22); fig.savefig(O + 'Figure_5.pdf'); plt.close(fig)
# ------------------------------------------------ Figure 6: allocation
ms = [m for m in ('ResNet-18', 'ResNet-50', 'DeiT-S', 'ViT-B') if m in D]; fig, ax = plt.subplots(2, len(ms), figsize=(7.16, 3.3), sharex=True)
ST = {'uniform': ('#595959', '>', ':', 'Uniform'), 'Taylor': ('#CC79A7', 'D', '-.', 'Taylor'), 'Fisher': ('#0072B2', 's', '--', 'Fisher'), 'Relevance': ('#E69F00', 'v', ':', 'Relevance'), 'EAQ': ('#D55E00', 'o', '-', 'EAQ')}
for j, m in enumerate(ms):
    for i, k in enumerate(('Saliency', 'Grad-CAM')):
        a = ax[i, j]
        for me, (c, mk, ls, lb) in ST.items(): g = D[m].query('method==@me and map==@k and budget in [3,4,5]').groupby('budget').pearson.mean(); a.plot(g.index, g.values, color=c, marker=mk, ls=ls, label=lb, lw=1.8 if me == 'EAQ' else 1.3, ms=4)
        a.set_xticks([3, 4, 5]); a.set_xlim(2.8, 5.2)
        if i == 0: a.set_title(m)
        if i: a.set_xlabel('Budget $B$ (bits/weight)')
        if not j: a.set_ylabel(f'{k}, Pearson $F$')
top_legend(fig, ax[0, 0], 5); fig.subplots_adjust(left=.075, right=.995, top=.86, bottom=.12, wspace=.22, hspace=.14); fig.savefig(O + 'Figure_6.pdf'); plt.close(fig)
# ------------------------------------------------ Figure 7: bits per layer
m = 'ResNet-50' if has('ResNet-50') else 'ResNet-18'; m2 = 'ViT-B' if 'ViT-B' in D and True else 'DeiT-S'
fig, ax = plt.subplots(2, 1, figsize=(3.5, 2.75))
for a, q in zip(ax, (m, m2)):
    c = CONF[q]
    for me, col, ls, lb in (('EAQ', '#D55E00', '-', 'EAQ'), ('Fisher', '#0072B2', '--', 'Fisher')):
        b = json.loads(c.query('method==@me and budget==4').bits.iloc[0]); a.step(range(1, len(b) + 1), b, where='mid', color=col, ls=ls, lw=1.2, label=lb)
    a.axhline(4, color='k', lw=.7, ls=':'); a.set_ylabel('Bits'); a.set_yticks([2, 4, 6, 8]); a.set_ylim(1.6, 8.6); a.text(.98, .9, q, transform=a.transAxes, ha='right', va='top')
ax[1].set_xlabel('Layer index, input to output'); ax[0].legend(ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.27)); fig.subplots_adjust(left=.11, right=.99, top=.92, bottom=.14, hspace=.22); fig.savefig(O + 'Figure_7.pdf'); plt.close(fig)
# ------------------------------------------------ Figure 8: qualitative
if os.path.exists(R + 'qual.npz'):
    z = np.load(R + 'qual.npz'); fig, ax = plt.subplots(3, 7, figsize=(7.16, 3.2)); ms_, sd = {'ResNet-50': ([.485, .456, .406], [.229, .224, .225]), 'ViT-B': ([.5] * 3, [.5] * 3)}, 0
    for r_ in range(3):
        x = z['ResNet-50_x'][r_].transpose(1, 2, 0) * ms_['ResNet-50'][1] + ms_['ResNet-50'][0]; ax[r_, 0].imshow(x.clip(0, 1))
        for j, (mm, tag) in enumerate((mm, tag) for mm in ('ResNet-50', 'ViT-B') for tag in ('fp', 'uni', 'eaq')):
            y = z[mm + '_x'][r_].transpose(1, 2, 0) * ms_[mm][1] + ms_[mm][0]; h = z[f'{mm}_{tag}_Grad-CAM'][r_]; k = int(len(h) ** .5); h = h.reshape(k, k); a = ax[r_, j + 1]
            a.imshow(y.clip(0, 1).mean(2), cmap='gray'); a.imshow(h / max(h.max(), 1e-12), cmap='viridis', alpha=.6, extent=(0, 224, 224, 0), interpolation='bilinear')
            if tag != 'fp': f = np.corrcoef(h.ravel(), z[f'{mm}_fp_Grad-CAM'][r_])[0, 1]; a.text(6, 212, f'$F$ = {f:.2f}', color='w', fontsize=7, bbox=dict(fc='k', ec='none', alpha=.6, pad=1.2)); print(r_, mm, tag, round(f, 3))
    for a, t in zip(ax[0], ['Input', 'ResNet-50, 32 bits', 'uniform, 4 bits', 'EAQ, 4 bits', 'ViT-B, 32 bits', 'uniform, 4 bits', 'EAQ, 4 bits']): a.set_title(t, fontsize=7.5)
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.subplots_adjust(left=.003, right=.997, top=.94, bottom=.005, wspace=.03, hspace=.03); fig.savefig(O + 'Figure_8.pdf', dpi=300); plt.close(fig)
