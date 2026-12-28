import os, pickle, numpy as np, torch, timm
from PIL import Image
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
TIMM = {'ResNet-18': ('resnet18.tv_in1k', 'cnn'), 'ResNet-50': ('resnet50.tv_in1k', 'cnn'),
        'DeiT-S': ('deit_small_patch16_224.fb_in1k', 'vit'), 'ViT-B': ('vit_base_patch16_224.augreg_in21k_ft_in1k', 'vit')}
def timm_model(name):
    n, kind = TIMM[name]; m = timm.create_model(n, pretrained=True).eval()
    for a in m.modules():
        if hasattr(a, 'fused_attn'): a.fused_attn = False      # needed for double backward
        if isinstance(a, torch.nn.ReLU): a.inplace = False
    return m, (m.layer4 if kind == 'cnn' else m.blocks[-1].norm1), kind
def inv2(name, idx):
    """ImageNetV2 matched frequency, item idx of a fixed permutation."""
    root = os.path.join(D, 'inv2', 'imagenetv2-matched-frequency-format-val')
    fs = sorted((int(c), f) for c in os.listdir(root) for f in os.listdir(os.path.join(root, c)))
    p = np.random.default_rng(0).permutation(len(fs))
    cfg = timm.data.resolve_data_config({}, model=timm.create_model(TIMM[name][0]))
    tf = timm.data.create_transform(**cfg); X, Y = [], []
    for i in idx:
        c, f = fs[p[i]]; X.append(tf(Image.open(os.path.join(root, str(c), f)).convert('RGB'))); Y.append(c)
    return torch.stack(X), torch.tensor(Y)
def cifar(train=False):
    r = os.path.join(D, 'cifar', 'cifar-10-batches-py')
    fs = [f'data_batch_{i}' for i in range(1, 6)] if train else ['test_batch']
    X, Y = [], []
    for f in fs:
        d = pickle.load(open(os.path.join(r, f), 'rb'), encoding='bytes'); X.append(d[b'data']); Y += d[b'labels']
    X = torch.tensor(np.concatenate(X)).reshape(-1, 3, 32, 32).float() / 255
    m = torch.tensor([.4914, .4822, .4465])[None, :, None, None]; s = torch.tensor([.2023, .1994, .2010])[None, :, None, None]
    return (X - m) / s, torch.tensor(Y)
