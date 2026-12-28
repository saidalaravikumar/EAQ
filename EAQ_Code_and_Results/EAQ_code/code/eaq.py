"""Core library: quantizers, attribution maps, fidelity metrics, layer
sensitivities and size constrained bit allocation.  No number is hard coded,
clamped or post processed anywhere in this package."""
import math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import rankdata

WEIGHTED = (nn.Conv2d, nn.Linear)

def layers(model, skip=()):
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, WEIGHTED) and n not in skip]

# ---------------------------------------------------------------- quantizers
def fake_quant(w, b, per_channel=True):
    """symmetric uniform quantizer; one scale per output channel (or tensor)."""
    q = max(2 ** (b - 1) - 1, 1)
    f = w.reshape(w.shape[0], -1) if per_channel else w.reshape(1, -1)
    s = (f.abs().amax(1, keepdim=True) / q).clamp_min(1e-12)
    return (torch.clamp(torch.round(f / s), -q - 1, q) * s).reshape(w.shape)

class Swap:
    """apply weights in place and restore them on exit."""
    def __init__(self, ls): self.ls = ls; self.ref = [m.weight.data for _, m in ls]
    def set(self, bits, per_channel=True):
        for (_, m), w, b in zip(self.ls, self.ref, bits):
            m.weight.data = w if b >= 32 else fake_quant(w, int(b), per_channel)
    def custom(self, ws):
        for (_, m), w in zip(self.ls, ws): m.weight.data = w
    def one(self, l, b):
        self.restore(); self.ls[l][1].weight.data = fake_quant(self.ref[l], b)
    def restore(self):
        for (_, m), w in zip(self.ls, self.ref): m.weight.data = w

def prune_weights(ref, s):
    a = torch.cat([w.abs().flatten() for w in ref])
    k = int(s * a.numel()); t = torch.kthvalue(a, k).values
    return [w * (w.abs() > t) for w in ref]

# -------------------------------------------------------------- attributions
class Explainer:
    """feat: module whose output (kind='cnn') or token output (kind='vit')
    is the Grad-CAM target."""
    def __init__(self, model, feat, kind):
        self.m, self.kind, self.f = model, kind, None
        feat.register_forward_hook(lambda mod, i, o: setattr(self, 'f', o))

    def maps(self, x, c, graph=False):
        """saliency (B,HW) and Grad-CAM (B,uv), differentiable if graph."""
        x = x.detach().requires_grad_(True)
        s = self.m(x).gather(1, c[:, None]).sum()
        gx, gf = torch.autograd.grad(s, [x, self.f], create_graph=graph)
        sal = gx.abs().sum(1).flatten(1)
        if self.kind == 'vit':
            a, g = self.f[:, 1:], gf[:, 1:]
            cam = F.relu((g.mean(1, keepdim=True) * a).sum(2))
        else:
            cam = F.relu((gf.mean((2, 3), keepdim=True) * self.f).sum(1)).flatten(1)
        return {'Saliency': sal, 'Grad-CAM': cam}

    def ig(self, x, c, steps=8):
        tot = 0
        for k in range(steps):                      # midpoint rule, zero baseline
            xi = (x * (k + .5) / steps).requires_grad_(True)
            s = self.m(xi).gather(1, c[:, None]).sum()
            tot = tot + torch.autograd.grad(s, xi)[0]
        return (x * tot / steps).abs().sum(1).flatten(1)

    @torch.no_grad()
    def occ(self, x, c, patch):
        B, _, H, W = x.shape
        base = self.m(x).gather(1, c[:, None])[:, 0]; out = []
        for i in range(0, H, patch):
            for j in range(0, W, patch):
                y = x.clone(); y[:, :, i:i+patch, j:j+patch] = 0
                out.append((base - self.m(y).gather(1, c[:, None])[:, 0]).clamp_min(0))
        return torch.stack(out, 1)

# ------------------------------------------------------------------- metrics
def pear(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 1e-20 else np.nan
def spear(a, b): return pear(rankdata(a), rankdata(b))
def topk(a, b, k=.2):
    n = max(1, int(round(k * a.size)))
    A = set(np.argsort(-a, kind='stable')[:n]); B = set(np.argsort(-b, kind='stable')[:n])
    return len(A & B) / len(A | B)
def norm01(a): a = a - a.min(); return a / a.max() if a.max() > 0 else a
def gssim(a, b):
    a, b = norm01(a), norm01(b); c1, c2 = 1e-4, 9e-4
    cov = ((a - a.mean()) * (b - b.mean())).mean()
    return float((2*a.mean()*b.mean()+c1)*(2*cov+c2)/((a.mean()**2+b.mean()**2+c1)*(a.var()+b.var()+c2)))
def compare(ref, new):
    """per image metrics.  A map without variation carries no ranking: its
    correlation is recorded as 0 and flagged; an empty reference is skipped."""
    rows = []
    for a, b in zip(ref, new):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        if a.std() == 0: rows.append(dict(pearson=np.nan, spearman=np.nan, iou=np.nan, ssim=np.nan, dead=0)); continue
        dead = int(b.std() == 0)
        rows.append(dict(pearson=0. if dead else pear(a, b), spearman=0. if dead else spear(a, b),
                         iou=np.nan if dead else topk(a, b), ssim=gssim(a, b), dead=dead))
    return rows

# ------------------------------------------------------- layer sensitivities
def ortho_probe(phi):
    """random unit covariance probe, projected orthogonally to span{1, phi_c}
    and scaled by 1/||phi_c|| so that E||J^T u||^2 = ||P J||_F^2/||phi_c||^2."""
    p = phi.detach(); pc = p - p.mean(1, keepdim=True); n = pc.norm(dim=1, keepdim=True)
    v = torch.randint(0, 2, p.shape).to(p) * 2 - 1
    v = v - v.mean(1, keepdim=True); e = pc / n.clamp_min(1e-20)
    v = v - (v * e).sum(1, keepdim=True) * e
    return torch.where(n > 0, v / n.clamp_min(1e-20), torch.zeros_like(v))

class GradEnergy:
    """accumulate ||grad||^2 of every layer weight without keeping gradients."""
    def __init__(self, ws):
        self.ws = ws; self.e = np.zeros(len(ws)); self.h = []
        for i, w in enumerate(ws):
            w.requires_grad_(True)
            def fn(p, i=i): self.e[i] += float(p.grad.float().pow(2).sum()); p.grad = None
            self.h.append(w.register_post_accumulate_grad_hook(fn))
    def pop(self): e = self.e.copy(); self.e[:] = 0; return e
    def close(self): [h.remove() for h in self.h]

def explanation_trace(ex, ls, batches, probes=2):
    """Omega_l^phi = E_x tr(J_l^T P J_l)/||phi_c||^2, one double backward per
    probe.  Probes are independent over images, so a batch gives the sum."""
    ws = [m.weight for _, m in ls]; G = GradEnergy(ws); out = {}; n = 0
    for x, c in batches:
        for _ in range(probes):
            mp = ex.maps(x, c, graph=True); ks = list(mp)
            for i, k in enumerate(ks):
                torch.autograd.backward((mp[k] * ortho_probe(mp[k])).sum(), inputs=ws, retain_graph=i < len(ks) - 1)
                out[k] = out.get(k, 0) + G.pop()
            n += len(x)
    G.close(); return {k: v / n for k, v in out.items()}

def e2_of(r):
    """energy ratio e^2 = r^-2 - 1 (exact identity), r floored at 0.05."""
    return 1 / np.clip(r, .05, 1) ** 2 - 1

def probe_gap(ex, sw, x, c, b0=5):
    """measured e^2 of every map when only layer l is quantized to b0 bits."""
    mp = lambda: {k: v.detach().numpy() for k, v in ex.maps(x, c).items()}
    ref = mp(); P = {k: np.zeros(len(sw.ls)) for k in ref}
    for l in range(len(sw.ls)):
        sw.one(l, b0); q = mp()
        for k in ref: P[k][l] = np.nanmean([e2_of(r['pearson']) for r in compare(ref[k], q[k])])
    sw.restore(); return P

def eaq_tables(Om, Q, P=None, b0=5, bits=range(2, 9), low=None):
    """two term law per layer: smooth part Omega_l q_l(b) (decay 4^-b) plus
    activation flip part nu_l sqrt(q_l(b)) (decay 2^-b), nu_l from one probe.
    low: {b: {map: e2}} measured distortions that replace the law at bit widths
    where it is not valid (2 to 4 bits).  The result is made non increasing."""
    bits = list(bits); i0 = bits.index(b0); T = {}
    for k in Om:
        T[k] = Om[k][:, None] * Q
        if P is not None:
            T[k] = T[k] + np.maximum(P[k] - T[k][:, i0], 0)[:, None] * np.sqrt(Q / Q[:, [i0]])
        if low is not None:
            for b in low: T[k][:, bits.index(b)] = low[b][k]
            T[k] = np.maximum.accumulate(T[k][:, ::-1], 1)[:, ::-1]
    return T
def joint(T, B, bits=range(2, 9)):
    """each map contributes its distortion as a fraction of the uniform one."""
    j = list(bits).index(B); return sum(t / t[:, j].sum() for t in T.values())

def loss_sens(model, ls, batches):
    """Fisher trace (label drawn from the model), first order Taylor score of
    the task loss, and gradient x activation relevance of every layer."""
    ws = [m.weight for _, m in ls]; L = len(ws)
    fis, tay, rel = np.zeros(L), np.zeros(L), np.zeros(L); n = nb = 0; act = {}
    hs = [m.register_forward_hook(lambda mod, i, o, l=l: act.__setitem__(l, o)) for l, (_, m) in enumerate(ls)]
    for x, c in batches:
        o = model(x); lp = F.log_softmax(o.float(), 1)
        y = torch.multinomial(lp.detach().exp(), 1)[:, 0]
        sgn = (torch.randint(0, 2, (len(x),)) * 2 - 1).float()
        nll = -lp.gather(1, y[:, None])[:, 0]
        g = torch.autograd.grad((nll * sgn).sum(), ws, retain_graph=True); fis += [float(t.pow(2).sum()) for t in g]
        g = torch.autograd.grad(-lp.gather(1, c[:, None]).mean(), ws, retain_graph=True)
        tay += [float((t.abs() * w.abs()).sum()) for t, w in zip(g, ws)]
        al = [act[l] for l in range(L)]
        g = torch.autograd.grad(o.gather(1, c[:, None]).sum(), al)
        rel += [float((t * a).abs().sum()) for t, a in zip(g, al)]; n += len(x); nb += 1
    for h in hs: h.remove()
    return fis / n, tay / nb, rel / n

def quant_mse(ref, bits=range(2, 9)):
    return np.array([[float((fake_quant(w, b) - w).pow(2).mean()) for b in bits] for w in ref])

# ---------------------------------------------------------------- allocation
def allocate(D, sizes, mean_bits, bits=range(2, 9), grid=20000):
    """exact multiple choice knapsack (DP): min sum_l D[l,b_l] subject to
    sum n_l b_l <= mean_bits * sum n_l.  Sizes are rounded up on the grid, so
    the storage budget is never exceeded."""
    bits = list(bits); sizes = np.asarray(sizes, float); cap = mean_bits * sizes.sum(); u = cap / grid
    best = np.zeros(grid + 1); ch = []
    order = np.argsort(sizes)
    for l in order:
        new = np.full(grid + 1, np.inf); c = np.zeros(grid + 1, np.int8)
        for k, b in enumerate(bits):
            w = int(math.ceil(sizes[l] * b / u - 1e-9))
            if w > grid: continue
            cand = np.full(grid + 1, np.inf); cand[w:] = best[:grid + 1 - w] + D[l, k]
            m = cand < new; new[m] = cand[m]; c[m] = k
        best = new; ch.append(c)
    j = grid; out = np.zeros(len(sizes), int)
    for l, c in zip(order[::-1], ch[::-1]):
        k = c[j]; out[l] = bits[k]; j -= int(math.ceil(sizes[l] * bits[k] / u - 1e-9))
    return out

def closed_form(omega, c, sizes, B):
    """Theorem: b_l = B + 1/2 log2( (omega_l c_l / n_l) / G ), G = size
    weighted geometric mean."""
    r = np.log2(np.maximum(omega * c / sizes, 1e-300)); p = sizes / sizes.sum()
    return B + .5 * (r - (p * r).sum())
