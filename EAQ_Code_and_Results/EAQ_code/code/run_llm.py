"""Token attributions of a causal language model on WikiText-2."""
import sys, time, json, glob, warnings, os; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from eaq import *; from transformers import AutoModelForCausalLM, AutoTokenizer
name = sys.argv[1]; tag = name.split('/')[-1]; torch.manual_seed(0); T0 = time.time(); NP, NIG, LEN = 48, 16, 48
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation='eager').eval()
f = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/'))[0]
def text(s): return tok('\n'.join(pd.read_parquet(glob.glob(f + s + '*')[0])['text']), return_tensors='pt').input_ids[0]
te, tr = text('test'), text('validation')
rng = np.random.default_rng(0)
win = lambda t, k, r: torch.stack([t[i:i+LEN] for i in r.choice(len(t) // LEN, k, replace=False) * LEN])
Ie, Ic = win(te, NP, rng), win(tr, 16, np.random.default_rng(1)); emb = model.get_input_embeddings()
def last(e): return model(inputs_embeds=e, use_cache=False).logits[:, -1].float()
with torch.no_grad(): Ee, Ec = emb(Ie), emb(Ic); ce = last(Ee).argmax(1); cc = last(Ec).argmax(1)
class TokEx:
    def maps(self, e, c, graph=False):
        e = e.detach().requires_grad_(True); g = torch.autograd.grad(last(e).gather(1, c[:, None]).sum(), e, create_graph=graph)[0][:, 1:]
        return {'Saliency': (g.pow(2).sum(2) + 1e-24).sqrt(), 'GradxInput': (g * e[:, 1:]).sum(2).abs()}
    def ig(self, e, c, S=6):
        t = 0
        for k in range(S):
            x = (e * (k + .5) / S).detach().requires_grad_(True); t = t + torch.autograd.grad(last(x).gather(1, c[:, None]).sum(), x)[0]
        return (e * t / S)[:, 1:].sum(2).abs()
ex = TokEx(); ls = [(a, b) for a, b in model.named_modules() if isinstance(b, nn.Linear) and a != 'lm_head']
for p in model.parameters(): p.requires_grad_(False)
n = np.array([b.weight.numel() for _, b in ls]); L = len(ls); print(L, n.sum(), flush=True)
ref16 = [b.weight.data.bfloat16() for _, b in ls]           # checkpoint is stored in bf16: lossless
def setb(bits):
    for (_, a), w, b in zip(ls, ref16, bits): a.weight.data.copy_(w.float() if b >= 32 else fake_quant(w.float(), int(b)))
def maps():
    o = {}
    for i in range(0, NP, 8):
        for k, v in ex.maps(Ee[i:i+8], ce[i:i+8]).items(): o.setdefault(k, []).append(v.detach().numpy())
    o = {k: np.concatenate(v) for k, v in o.items()}; o['IG'] = np.concatenate([ex.ig(Ee[i:i+8], ce[i:i+8]).numpy() for i in range(0, NIG, 8)]); return o
def ppl(N=16, S=256):
    s = 0
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        for i in range(0, N, 4):
            x = torch.stack([te[(i + j) * S:(i + j + 1) * S] for j in range(4)]); s += float(F.cross_entropy(model(x, use_cache=False).logits[:, :-1].float().flatten(0, 1), x[:, 1:].flatten())) * 4
    return float(np.exp(s / N))
ref = maps(); rows, conf = [], []
def run(method, B, bits):
    setb(bits); q = maps()
    with torch.no_grad(): ag = float((torch.cat([last(Ee[i:i+16]) for i in range(0, NP, 16)]).argmax(1) == ce).float().mean())
    conf.append(dict(model=tag, method=method, budget=B, ppl=ppl(), agree=ag, size=float((n * np.array(bits)).sum() / n.sum()), bits=json.dumps([int(b) for b in bits])))
    for k in ref:
        for i, r in enumerate(compare(ref[k], q[k])): rows.append(dict(model=tag, method=method, budget=B, map=k, img=i, **r))
    print(f"{time.time()-T0:.0f}s", method, B, round(conf[-1]['ppl'], 2), round(ag, 3), {k: round(float(np.nanmean([r['spearman'] for r in rows[-(2*NP+NIG):] if r['map'] == k])), 3) for k in ref}, flush=True)
    pd.DataFrame(rows).to_csv(f'../results/{tag}_img.csv', index=False); pd.DataFrame(conf).to_csv(f'../results/{tag}_conf.csv', index=False)
run('fp32', 32, [32] * L)
big = '1.5B' in name
for b in (10, 8, 6, 5, 4) + (() if big else (3,)): run('uniform', b, [b] * L)
if big: print('DONE (scaling law only)'); sys.exit()
setb([32] * L); t = time.time(); Bt = [(Ec[i:i+4], cc[i:i+4]) for i in range(0, 16, 4)]
Om = explanation_trace(ex, ls, Bt); t1 = time.time() - t
# loss based scores on the same prompts
ws = [b.weight for _, b in ls]; G = GradEnergy(ws)
for e, c in Bt:
    lp = F.log_softmax(last(e), 1); y = torch.multinomial(lp.detach().exp(), 1); sg = (torch.randint(0, 2, (len(e),)) * 2 - 1).float()
    torch.autograd.backward((lp.gather(1, y)[:, 0] * sg).sum(), inputs=ws)
fis = G.pop() / 16; G.close(); [w.requires_grad_(False) for w in ws]
A = {}; hk = [b.register_forward_hook(lambda mod, i, o, l=l: A.__setitem__(l, o)) for l, (_, b) in enumerate(ls)]; rel = np.zeros(L)
for e, c in Bt:
    s = last(e.detach().requires_grad_(True)).gather(1, c[:, None]).sum(); al = [A[l] for l in range(L)]
    rel += [float((g * a).abs().sum()) for g, a in zip(torch.autograd.grad(s, al), al)]
[h.remove() for h in hk]; A.clear()
Q = np.array([[float((fake_quant(w.float(), b) - w.float()).pow(2).mean()) for b in range(2, 9)] for w in ref16]); 
t = time.time(); low = {b: {k: np.zeros(L) for k in Om} for b in (2, 3, 4)}; mp = lambda: {k: v.detach().numpy() for k, v in ex.maps(Ec[:4], cc[:4]).items()}
for p in model.parameters(): p.requires_grad_(False)
r0 = mp()
for l, (_, a) in enumerate(ls):
    for b in low:
        a.weight.data.copy_(fake_quant(ref16[l].float(), b)); q = mp()
        for k in Om: low[b][k][l] = np.nanmean([e2_of(r['pearson']) for r in compare(r0[k], q[k])])
    a.weight.data.copy_(ref16[l].float())
print('probe s', time.time() - t, flush=True); T = eaq_tables(Om, Q, low=low)
np.savez(f'../results/{tag}_sens.npz', n=n, Q=Q, fis=fis, rel=rel, **{'Om_' + k: v for k, v in Om.items()}); print('trace s', t1, flush=True)
four = np.array([4. ** -b for b in range(2, 9)])[None]
for B in (3, 4, 5):
    for k, D in {'Fisher': fis[:, None] * Q, 'Relevance': rel[:, None] * four, 'EAQ': joint(T, B)}.items(): run(k, B, allocate(D, n, B))
print('DONE', time.time() - T0)
