"""Checks of the theory. (A) split of the gradient change into the part with
the reference activation pattern and the part caused by activation flips.
(B) tightness of the norm product bound, the pattern free bound and the
trace prediction on plain chain networks."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from eaq import *; from zoo import *; from dataset import make_dataset, normalise
BITS = (12, 10, 8, 7, 6, 5, 4, 3); torch.manual_seed(0)
class Replay:
    """record, then replay, ReLU masks and max pooling choices."""
    def __init__(self, m):
        self.mode = 'off'; self.s = {}
        for i, a in enumerate(m.modules()):
            if isinstance(a, nn.ReLU): a.inplace = False; a.register_forward_hook(lambda mod, x, o, i=i: self.relu(i, x[0], o))
            if isinstance(a, nn.MaxPool2d): a.register_forward_hook(lambda mod, x, o, i=i: self.pool(i, mod, x[0], o))
    def relu(self, i, x, o):
        if self.mode == 'rec': self.s[i] = (x > 0).detach()
        if self.mode == 'rep': return x * self.s[i]
        if self.mode == 'cnt': self.f.append(((x > 0) != self.s[i]).float().mean().item())
    def pool(self, i, mod, x, o):
        if self.mode == 'rec': self.s[i] = F.max_pool2d(x, mod.kernel_size, mod.stride, mod.padding, return_indices=True)[1]
        if self.mode == 'rep': return x.flatten(2).gather(2, self.s[i].flatten(2)).reshape(o.shape)
def grad(m, x, c):
    x = x.clone().requires_grad_(True); return torch.autograd.grad(m(x).gather(1, c[:, None]).sum(), x)[0].flatten(1).detach()
def split(name, m, X):
    R = Replay(m); ls = layers(m); sw = Swap(ls); out = []
    with torch.no_grad(): c = m(X).argmax(1)
    R.mode = 'rec'; g = grad(m, X, c); n2 = g.pow(2).sum(1)
    for b in BITS:
        sw.set([b] * len(ls)); R.mode = 'rep'; gs = grad(m, X, c); R.mode = 'cnt'; R.f = []; gq = grad(m, X, c); sw.restore()
        for i in range(len(X)):
            cs = lambda a, h: float(F.cosine_similarity(a[None], h[None]))
            # orthogonal energy relative to the parallel component
            out.append(dict(model=name, bits=b, img=i, total=float((gq[i]-g[i]).pow(2).sum()/n2[i]), smooth=float((gs[i]-g[i]).pow(2).sum()/n2[i]), flip=float((gq[i]-gs[i]).pow(2).sum()/n2[i]), frac=np.mean(R.f), par=float(((gq[i]-g[i])@g[i])/n2[i])))
        print(name, b, {k: round(float(np.median([o[k] for o in out if o['bits'] == b])), 7) for k in ('total', 'smooth', 'flip', 'frac', 'par')}, flush=True)
    return out
rows = []
for nm in ('ResNet-18', 'ResNet-50'):
    m, _, _ = timm_model(nm); X, _ = inv2(nm, range(300, 348 if nm == 'ResNet-18' else 332)); rows += split(nm, m, X)
# ---------------------------------------------------------------- (B)
class Chain(nn.Module):
    def __init__(s, k, w=(32, 32, 64, 64, 128, 128)):
        super().__init__(); c = 3; L = []
        for i, o in enumerate(w): L += [nn.Conv2d(c, o, 3, 2 if i in (2, 4) else 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]; c = o
        s.f = nn.Sequential(*L); s.h = nn.Linear(c, k)
    def forward(s, x): return s.h(s.f(x).mean((2, 3)))
def fold(m):
    L = []; mods = list(m.f)
    for i in range(0, len(mods), 3):
        c, b = mods[i], mods[i + 1]; n = nn.Conv2d(c.in_channels, c.out_channels, 3, c.stride, 1); g = b.weight / (b.running_var + b.eps).sqrt()
        n.weight.data = (c.weight * g[:, None, None, None]).detach(); n.bias.data = (b.bias - b.running_mean * g).detach(); L += [n, nn.ReLU()]
    m.f = nn.Sequential(*L); return m
def train(m, X, Y, ep):
    o = torch.optim.Adam(m.parameters(), 2e-3, weight_decay=5e-4); N = len(X); s = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, ep * (N // 128 + 1))
    for e in range(ep):
        p = torch.randperm(N); m.train()
        for i in range(0, N, 128): o.zero_grad(); F.cross_entropy(m(X[p[i:i+128]]), Y[p[i:i+128]]).backward(); o.step(); s.step()
    return fold(m.eval())
def opnorm(f, shape, it=60):
    x = torch.randn(1, *shape)
    for _ in range(it):
        x = (x / x.norm()).requires_grad_(True); y = f(x); x = torch.autograd.grad(y, x, y.detach())[0].detach()
    return float(x.norm() ** .5)
def bound(name, m, X):
    cv = [a for a in m.f if isinstance(a, nn.Conv2d)]; ops, shapes = [], []; h = X[:1]
    for a in cv: shapes.append(h.shape[1:]); h = F.relu(a(h))
    shapes.append(h.shape[1:]); W = [a.weight.data for a in cv] + [m.h.weight.data]
    lin = lambda l, w: (lambda x: F.conv2d(x, w, None, cv[l].stride, 1)) if l < len(cv) else (lambda x: F.linear(x.mean((2, 3)), w))
    N0 = [opnorm(lin(l, w), shapes[l]) for l, w in enumerate(W)]; L = len(W)
    with torch.no_grad(): c = m(X).argmax(1)
    def back(ws):
        """pre activations signals u_l = dS/dz_l and masks"""
        z = []; h = X.clone().requires_grad_(True); x0 = h
        for l, a in enumerate(cv): t = F.conv2d(h, ws[l], a.bias, a.stride, 1); z.append(t); h = F.relu(t)
        s = F.linear(h.mean((2, 3)), ws[-1], m.h.bias).gather(1, c[:, None]).sum()
        G = torch.autograd.grad(s, [x0] + z); return G[0].detach(), [t.detach() for t in G[1:]], [(t > 0).detach() for t in z]
    g, u, D = back(W); out = []
    class E: pass
    ls = [(str(i), a) for i, a in enumerate(cv)] + [('h', m.h)]; ex = Explainer(m, m.f, 'cnn')
    class Sig(Explainer):
        def maps(s, x, c, graph=False):
            x = x.detach().requires_grad_(True); return {'g': torch.autograd.grad(m(x).gather(1, c[:, None]).sum(), x, create_graph=graph)[0].flatten(1)}
    def probe(phi): p = phi.detach(); return (torch.randint(0, 2, p.shape) * 2. - 1) / p.norm(dim=1, keepdim=True)
    Gc = GradEnergy([a.weight for _, a in ls]); om = 0
    for _ in range(8):
        p = Sig(m, m.f, 'cnn').maps(X, c, True)['g']; torch.autograd.backward((p * probe(p)).sum(), inputs=[a.weight for _, a in ls]); om = om + Gc.pop()
    Gc.close(); om = om / 8 / len(X); gn = g.flatten(1).norm(dim=1)
    for b in BITS:
        Wq = [fake_quant(w, b) for w in W]; Ed = [q - w for q, w in zip(Wq, W)]
        Nq = [opnorm(lin(l, w), shapes[l]) for l, w in enumerate(Wq)]; Ne = [opnorm(lin(l, w), shapes[l]) for l, w in enumerate(Ed)]
        gq, uq, Dq = back(Wq); act = ((gq - g).flatten(1).norm(dim=1) / gn).numpy()
        prod = sum(Ne[l] * np.prod([N0[k] for k in range(L) if k != l]) for l in range(L)) / gn.numpy()
        # pattern free recursion from the output to the input
        B_ = torch.zeros(len(X)); un = [t.flatten(1).norm(dim=1) for t in u] + [torch.ones(len(X))]
        for l in range(L - 1, 0, -1):
            # W_l^T u_l before the mask of layer l-1
            sh = (len(X),) + tuple(shapes[l]); y = torch.zeros(sh, requires_grad=True)
            sig = u[l] if l < L - 1 else F.one_hot(c, W[-1].shape[0]).float()
            r = torch.autograd.grad(lin(l, W[l])(y), y, sig)[0]; fl = ((Dq[l-1].float() - D[l-1].float()) * r).flatten(1).norm(dim=1)
            B_ = Nq[l] * B_ + Ne[l] * un[l] + fl
        B_ = (Nq[0] * B_ + Ne[0] * un[0]) / gn
        q = np.array([float((e ** 2).mean()) for e in Ed]); tr = float(np.sqrt((om * q).sum()))
        for i in range(len(X)): out.append(dict(model=name, bits=b, img=i, actual=act[i], product=prod[i], patternfree=float(B_[i]), trace=tr))
        d = [o for o in out if o['bits'] == b]; print(name, b, {k: float(np.median([o[k] for o in d])) for k in ('actual', 'product', 'patternfree', 'trace')}, flush=True)
    return out
brow = []
X, Y, _ = make_dataset(3000, seed=5); X, mu, sd = normalise(X); Xt, Yt, _ = make_dataset(1000, seed=6); Xt, _, _ = normalise(Xt, mu, sd); f = lambda a: torch.tensor(a).permute(0, 3, 1, 2)
m = train(Chain(6), f(X), torch.tensor(Y), 10); print('chain synth acc', float((m(f(Xt)).argmax(1) == torch.tensor(Yt)).float().mean())); brow += bound('Chain-7 SynthShapes', m, f(Xt)[:64]); rows += split('Chain-7 SynthShapes', m, f(Xt)[:64])
X, Y = cifar(True); Xt, Yt = cifar(); m = train(Chain(10), X, Y, 6)
with torch.no_grad(): print('chain cifar acc', float((m(Xt[:2000]).argmax(1) == Yt[:2000]).float().mean()))
brow += bound('Chain-7 CIFAR-10', m, Xt[:64]); rows += split('Chain-7 CIFAR-10', m, Xt[:64])
pd.DataFrame(rows).to_csv('../results/split.csv', index=False); pd.DataFrame(brow).to_csv('../results/bound.csv', index=False)
