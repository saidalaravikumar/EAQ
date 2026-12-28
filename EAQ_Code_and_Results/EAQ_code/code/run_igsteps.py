"""Does path averaging remove the activation flip term?  Integrated Gradients
with 1 to 32 path steps on ResNet-18 under uniform quantization."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
from eaq import *; from zoo import *
m, feat, kind = timm_model('ResNet-18'); ex = Explainer(m, feat, kind); X, _ = inv2('ResNet-18', range(300, 316))
with torch.no_grad(): c = m(X).argmax(1)
ls = layers(m); sw = Swap(ls); S = (1, 2, 4, 8, 16, 32); rows = []
ref = {s: ex.ig(X, c, s).numpy() for s in S}
for b in (10, 9, 8, 7, 6):
    sw.set([b] * len(ls))
    for s in S:
        for i, r in enumerate(compare(ref[s], ex.ig(X, c, s).numpy())): rows.append(dict(bits=b, steps=s, img=i, **r))
    sw.restore(); print(b, flush=True)
pd.DataFrame(rows).to_csv('../results/igsteps.csv', index=False)
