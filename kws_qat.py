"""DS-CNN keyword spotting with quantization-aware training (QAT) at 32/8/4/2 bits.

Usage (Colab, GPU runtime):
    !python kws_qat.py prepare            # download Speech Commands v0.02, build cached features
    !python kws_qat.py run                # all precisions x seeds (see PROTOCOL.md)
    !python kws_qat.py smoke              # tiny synthetic test of the code path (NOT a result)

Everything that is a result is written to results/runs/*.json as it is produced.
"""
import os, sys, json, time, math, random, tarfile, urllib.request, glob
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results", "runs")
URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
LABELS = ["_silence_", "_unknown_"] + KEYWORDS       # 12 classes
SR = 16000
N_FRAMES, N_MFCC = 49, 10
BITS = [32, 8, 4, 2]
SEEDS = [0, 1, 2]
EPOCHS = 30
BATCH = 256
LR = 3e-3

# ------------------------------------------------------------------ data prep
def prepare():
    import torchaudio
    from scipy.io import wavfile
    os.makedirs(DATA, exist_ok=True)
    root = os.path.join(DATA, "speech_commands_v0.02")
    if not os.path.isdir(root):
        tgz = os.path.join(DATA, "sc.tar.gz")
        print("downloading", URL)
        urllib.request.urlretrieve(URL, tgz)
        os.makedirs(root, exist_ok=True)
        with tarfile.open(tgz) as t:
            t.extractall(root)
        os.remove(tgz)
    def lst(name):
        return set(open(os.path.join(root, name)).read().split())
    val_set, test_set = lst("validation_list.txt"), lst("testing_list.txt")
    mfcc = torchaudio.transforms.MFCC(
        sample_rate=SR, n_mfcc=N_MFCC, log_mels=True,
        melkwargs=dict(n_fft=640, win_length=640, hop_length=320, n_mels=40, f_min=20, f_max=4000))
    def feat(wav):                     # wav: float32 [16000]
        x = torch.from_numpy(wav)[None]
        m = mfcc(x)[0].T               # [frames, n_mfcc]
        return m[:N_FRAMES].numpy()
    def load(path):
        sr, w = wavfile.read(path)
        w = w.astype(np.float32) / 32768.0
        out = np.zeros(SR, np.float32); out[:min(SR, len(w))] = w[:SR]
        return out
    words = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.startswith("_"))
    split = {"train": [], "val": [], "test": []}
    for w in words:
        for f in sorted(glob.glob(os.path.join(root, w, "*.wav"))):
            rel = f"{w}/{os.path.basename(f)}"
            s = "val" if rel in val_set else "test" if rel in test_set else "train"
            lab = LABELS.index(w) if w in KEYWORDS else 1
            split[s].append((f, lab))
    noise = [load_long(p) for p in sorted(glob.glob(os.path.join(root, "_background_noise_", "*.wav")))]
    rng = np.random.RandomState(1234)       # fixed: dataset construction is the same for every model
    arrays = {}
    for s, items in split.items():
        kw = [(f, l) for f, l in items if l >= 2]
        unk = [(f, l) for f, l in items if l == 1]
        n_extra = int(round(len(kw) * 0.10))  # TF recipe: 10% silence, 10% unknown relative to keyword count
        unk = [unk[i] for i in rng.permutation(len(unk))[:n_extra]]
        X, Y = [], []
        for f, l in kw + unk:
            X.append(feat(load(f))); Y.append(l)
        for _ in range(n_extra):             # silence: 1 s crop of background noise, random gain 0..1 (0 = pure silence in 10% of cases)
            n = noise[rng.randint(len(noise))]
            st = rng.randint(0, len(n) - SR)
            g = 0.0 if rng.rand() < 0.1 else rng.rand()
            X.append(feat((n[st:st + SR] * g).astype(np.float32))); Y.append(0)
        arrays[s + "_x"] = np.stack(X).astype(np.float32)
        arrays[s + "_y"] = np.array(Y, np.int64)
        print(s, arrays[s + "_x"].shape, np.bincount(arrays[s + "_y"], minlength=12))
    np.savez_compressed(os.path.join(DATA, "features.npz"), **arrays)

def load_long(p):
    from scipy.io import wavfile
    sr, w = wavfile.read(p)
    return w.astype(np.float32) / 32768.0

# ------------------------------------------------------------------ quantizers
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return torch.round(x)
    @staticmethod
    def backward(ctx, g): return g
rnd = RoundSTE.apply

def quant_weight(w, bits, per_ch_dim=0):
    """Symmetric signed fake-quant, per output channel. bits=2 gives levels {-1,0,1}."""
    if bits >= 32: return w
    qmax = 2 ** (bits - 1) - 1
    dims = [d for d in range(w.dim()) if d != per_ch_dim]
    s = w.detach().abs().amax(dim=dims, keepdim=True).clamp_min(1e-8) / qmax
    return rnd(w / s).clamp(-qmax, qmax) * s

class ActQuant(nn.Module):
    """Unsigned fake-quant after ReLU with a learned clip (PACT-style). bits=32: identity."""
    def __init__(self, bits):
        super().__init__(); self.bits = bits
        self.alpha = nn.Parameter(torch.tensor(6.0)) if bits < 32 else None
    def forward(self, x):
        if self.bits >= 32: return x
        levels = 2 ** self.bits - 1
        a = self.alpha.abs() + 1e-4
        xc = torch.minimum(x, a)
        return rnd(xc * levels / a) * a / levels

class InQuant(nn.Module):
    """Signed fake-quant for the network input (MFCC), fixed clip range chosen from training data."""
    def __init__(self, bits, rng):
        super().__init__(); self.bits = bits; self.rng = rng
    def forward(self, x):
        if self.bits >= 32: return x
        qmax = 2 ** (self.bits - 1) - 1
        s = self.rng / qmax
        return rnd(torch.clamp(x, -self.rng, self.rng) / s).clamp(-qmax, qmax) * s

class QConv(nn.Conv2d):
    def __init__(self, *a, bits=32, **k):
        super().__init__(*a, **k); self.bits = bits
    def forward(self, x):
        return F.conv2d(x, quant_weight(self.weight, self.bits), self.bias, self.stride, self.padding, self.dilation, self.groups)

class QLinear(nn.Linear):
    def __init__(self, *a, bits=32, **k):
        super().__init__(*a, **k); self.bits = bits
    def forward(self, x):
        return F.linear(x, quant_weight(self.weight, self.bits), self.bias)

class DSCNN(nn.Module):
    """DS-CNN-S style network (Zhang et al. 2017, 'Hello Edge'): conv 10x4/2 + 4 depthwise-separable blocks, 64 channels."""
    def __init__(self, bits, in_range, ch=64, n_cls=12):
        super().__init__()
        self.inq = InQuant(bits, in_range)
        self.conv1 = QConv(1, ch, (10, 4), stride=(2, 2), padding=(5, 1), bias=False, bits=bits)
        self.bn1 = nn.BatchNorm2d(ch); self.aq1 = ActQuant(bits)
        self.blocks = nn.ModuleList()
        for _ in range(4):
            self.blocks.append(nn.ModuleDict(dict(
                dw=QConv(ch, ch, 3, padding=1, groups=ch, bias=False, bits=bits), bn_dw=nn.BatchNorm2d(ch), aq_dw=ActQuant(bits),
                pw=QConv(ch, ch, 1, bias=False, bits=bits), bn_pw=nn.BatchNorm2d(ch), aq_pw=ActQuant(bits))))
        self.fc = QLinear(ch, n_cls, bits=bits)
        self.drop = nn.Dropout(0.1)
    def forward(self, x):                      # x: [B, frames, mfcc]
        x = self.inq(x).unsqueeze(1)
        x = self.aq1(F.relu(self.bn1(self.conv1(x))))
        for b in self.blocks:
            x = b["aq_dw"](F.relu(b["bn_dw"](b["dw"](x))))
            x = b["aq_pw"](F.relu(b["bn_pw"](b["pw"](x))))
        x = self.drop(x.mean(dim=(2, 3)))
        return self.fc(x)

def storage(model, bits):
    """Weight bytes per protocol: conv/linear weights at `bits` bits, everything else (BN, biases, clips) at 32 bits."""
    w_params = sum(m.weight.numel() for m in model.modules() if isinstance(m, (QConv, QLinear)))
    other = sum(p.numel() for p in model.parameters()) - w_params
    return dict(weight_params=w_params, other_params=other,
                weight_bytes=w_params * bits / 8, other_bytes=other * 4,
                total_bytes=w_params * bits / 8 + other * 4)

# ------------------------------------------------------------------ train / eval
def augment(x):
    """Feature-level augmentation: random time shift (+-6 frames, zero fill) and small Gaussian noise."""
    B = x.shape[0]
    sh = torch.randint(-6, 7, (B,), device=x.device)
    idx = (torch.arange(x.shape[1], device=x.device)[None] - sh[:, None])
    valid = (idx >= 0) & (idx < x.shape[1])
    out = torch.gather(x, 1, idx.clamp(0, x.shape[1] - 1)[..., None].expand(-1, -1, x.shape[2])) * valid[..., None]
    return out + 0.05 * torch.randn_like(out)

@torch.no_grad()
def evaluate(model, x, y, dev):
    model.eval(); correct = 0
    for i in range(0, len(x), 1024):
        correct += (model(x[i:i + 1024].to(dev)).argmax(1).cpu() == y[i:i + 1024]).sum().item()
    return 100.0 * correct / len(x)

def run_one(bits, seed, data, dev, epochs=EPOCHS, tag=""):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    tx, ty, vx, vy, sx, sy = data
    mu, sd = tx.mean((0, 1), keepdim=True), tx.std((0, 1), keepdim=True)
    norm = lambda a: (a - mu) / sd
    tx, vx, sx = norm(tx), norm(vx), norm(sx)
    in_range = float(torch.quantile(tx.flatten()[::97].abs(), 0.999))
    tx, ty = tx.to(dev), ty.to(dev)             # training set lives on the GPU (speed only; no effect on results)
    model = DSCNN(bits, in_range).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    steps = epochs * math.ceil(len(tx) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
    best_val, best_state, hist = -1.0, None, []
    t0 = time.time()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(tx), device=dev)
        for i in range(0, len(tx), BATCH):
            b = perm[i:i + BATCH]
            xb, yb = augment(tx[b]), ty[b]
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        v = evaluate(model, vx, vy, dev)
        hist.append(v)
        if v > best_val:
            best_val = v; best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    # unique weight levels per layer (sanity check that the quantizer really limits precision)
    levels = {}
    if bits < 32:
        for n, m in model.named_modules():
            if isinstance(m, (QConv, QLinear)):
                qw = quant_weight(m.weight, bits)
                per_ch = [torch.unique(qw[c]).numel() for c in range(qw.shape[0])]
                levels[n] = max(per_ch)
        assert all(v <= 2 ** bits for v in levels.values()), levels
    test_acc = evaluate(model, sx, sy, dev)       # test set touched ONCE, after checkpoint selection
    res = dict(bits=bits, seed=seed, epochs=epochs, best_val_acc=best_val, test_acc=test_acc,
               val_curve=hist, max_weight_levels_per_channel=levels, storage=storage(model, bits),
               train_seconds=time.time() - t0, tag=tag)
    return res

def main_run():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(os.path.join(DATA, "features.npz"))
    data = tuple(torch.from_numpy(d[k]) for k in ("train_x", "train_y", "val_x", "val_y", "test_x", "test_y"))
    os.makedirs(OUT, exist_ok=True)
    for bits in BITS:
        for seed in SEEDS:
            path = os.path.join(OUT, f"b{bits}_s{seed}.json")
            if os.path.exists(path): print("skip", path); continue
            r = run_one(bits, seed, data, dev)
            json.dump(r, open(path, "w"), indent=1)
            print(f"bits={bits} seed={seed} val={r['best_val_acc']:.2f} test={r['test_acc']:.2f} ({r['train_seconds']:.0f}s)", flush=True)

def smoke():
    """Synthetic data, 2 epochs. Checks code runs and quantizers limit levels. Output is NOT a result."""
    torch.manual_seed(0)
    def fake(n):
        y = torch.randint(0, 12, (n,)); x = torch.randn(n, N_FRAMES, N_MFCC) + y[:, None, None].float() * 0.3
        return x, y
    tx, ty = fake(1500); vx, vy = fake(300); sx, sy = fake(300)
    global OUT
    for bits in BITS:
        r = run_one(bits, 0, (tx, ty, vx, vy, sx, sy), "cpu", epochs=2, tag="SMOKE-NOT-A-RESULT")
        print(bits, "val", round(r["best_val_acc"], 1), "levels", r["max_weight_levels_per_channel"].get("fc"), "bytes", r["storage"]["total_bytes"])

if __name__ == "__main__":
    {"prepare": prepare, "run": main_run, "smoke": smoke}[sys.argv[1]]()
