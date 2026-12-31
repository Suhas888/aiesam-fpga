"""
ECG arrhythmia classification (MIT-BIH, AAMI 5 classes) with a small MHSA
transformer, evaluated with exact INT8 and with the professor's AIESAM8
multiplier (unchanged, bit-exact emulation from accuracy_eval_prof.py).

Splits:
  intra : stratified 80/20 beat split (common in hardware papers)
  inter : de Chazal DS1 (train) / DS2 (test) inter-patient split
"""
import json, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, wfdb
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import accuracy_eval_prof as P

DB = "ecg_data/mit-bih-arrhythmia-database-1.0.0/"
AAMI = {**{s: 0 for s in "NLRej"}, **{s: 1 for s in "AaJS"}, **{s: 2 for s in "VE"},
        "F": 3, **{s: 4 for s in "/fQ"}}
PACED = {"102", "104", "107", "217"}
DS1 = "101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230".split()
DS2 = "100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234".split()
PRE, POST = 90, 170                      # 260-sample beat window (0.72 s @ 360 Hz)


def load(records):
    X, Y = [], []
    for r in records:
        sig = wfdb.rdrecord(DB + r).p_signal[:, 0]
        ann = wfdb.rdann(DB + r, "atr")
        for s, sym in zip(ann.sample, ann.symbol):
            if sym in AAMI and s - PRE >= 0 and s + POST <= len(sig):
                b = sig[s - PRE:s + POST]
                X.append((b - b.mean()) / (b.std() + 1e-6)); Y.append(AAMI[sym])
    return np.array(X, np.float32)[:, None, :], np.array(Y)


# ---------------------------------------------------------------- datapath
MODE = {"proj": "fp32", "qk": "fp32", "av": "fp32", "mlp": "fp32"}


def qmm(a, b, mode):
    """a @ b in fp32 / exact int8 / AIESAM (per-tensor symmetric INT8)."""
    if mode == "fp32":
        return a @ b
    qa, sa = P.quant(a); qb, sb = P.quant(b)
    y = qa @ qb if mode == "int8" else P.aiesam_op(qa, qb, lambda x, z: x @ z)
    return y * sa * sb


def qlinear(x, lin, mode):
    if mode == "fp32":
        return lin(x)
    qx, sx = P.quant(x); qw, sw = P.quant(lin.weight, dim=1)          # per-output-channel
    wt = qw.t()
    y = qx @ wt if mode == "int8" else P.aiesam_op(qx, wt, lambda a, b: a @ b)
    return y * sx * sw.t() + lin.bias


class MHSA(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h, s.dh = h, d // h
        s.qkv = nn.Linear(d, 3 * d); s.out = nn.Linear(d, d)

    def forward(s, x):
        B, T, D = x.shape
        q, k, v = qlinear(x, s.qkv, MODE["proj"]).view(B, T, 3, s.h, s.dh).permute(2, 0, 3, 1, 4)
        att = qmm(q, k.transpose(-1, -2), MODE["qk"]) / s.dh ** 0.5
        o = qmm(att.softmax(-1), v, MODE["av"]).transpose(1, 2).reshape(B, T, D)
        return qlinear(o, s.out, MODE["proj"])


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.n1, s.n2, s.att = nn.LayerNorm(d), nn.LayerNorm(d), MHSA(d, h)
        s.f1, s.f2, s.drop = nn.Linear(d, 2 * d), nn.Linear(2 * d, d), nn.Dropout(0.1)

    def forward(s, x):
        x = x + s.drop(s.att(s.n1(x)))
        y = F.gelu(qlinear(s.n2(x), s.f1, MODE["mlp"]))
        return x + s.drop(qlinear(y, s.f2, MODE["mlp"]))


class ECGT(nn.Module):
    def __init__(s, d=64, h=4, L=2, patch=10):
        super().__init__()
        s.emb = nn.Conv1d(1, d, patch, patch)
        s.cls = nn.Parameter(torch.zeros(1, 1, d))
        s.pos = nn.Parameter(torch.randn(1, (PRE + POST) // patch + 1, d) * 0.02)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
        s.norm, s.head = nn.LayerNorm(d), nn.Linear(d, 5)

    def forward(s, x):
        x = s.emb(x).transpose(1, 2)
        x = torch.cat([s.cls.expand(len(x), -1, -1), x], 1) + s.pos
        for b in s.blocks:
            x = b(x)
        return s.head(s.norm(x[:, 0]))


def evaluate(model, X, Y, dev):
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            preds.append(model(torch.from_numpy(X[i:i + 1024]).to(dev)).argmax(1).cpu())
    p = torch.cat(preds).numpy()
    return 100 * (p == Y).mean(), 100 * f1_score(Y, p, average="macro")


def run(split, dev):
    torch.manual_seed(0); np.random.seed(0)
    if split == "intra":
        recs = sorted({f[:3] for f in __import__("os").listdir(DB) if f.endswith(".dat")} - PACED)
        X, Y = load(recs)
        Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=0)
    else:
        Xtr, Ytr = load(DS1); Xte, Yte = load(DS2)
    model = ECGT().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    w = torch.tensor(len(Ytr) / (5 * np.maximum(np.bincount(Ytr, minlength=5), 1)), dtype=torch.float32).to(dev)
    w = w.clamp(max=20.0) if split == "inter" else None
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    for ep in range(30):
        model.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(model(Xt[idx].to(dev)), Yt[idx].to(dev), weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
    out = {"train_beats": int(len(Ytr)), "test_beats": int(len(Yte))}
    configs = {
        "fp32":               dict(proj="fp32", qk="fp32", av="fp32", mlp="fp32"),
        "int8_all":           dict(proj="int8", qk="int8", av="int8", mlp="int8"),
        "aiesam_qk":          dict(proj="int8", qk="aiesam", av="int8", mlp="int8"),
        "aiesam_mhsa":        dict(proj="aiesam", qk="aiesam", av="aiesam", mlp="int8"),
        "aiesam_all_matmuls": dict(proj="aiesam", qk="aiesam", av="aiesam", mlp="aiesam"),
    }
    for name, cfg in configs.items():
        MODE.update(cfg)
        acc, f1 = evaluate(model, Xte, Yte, dev)
        out[name] = {"acc": round(acc, 2), "macro_f1": round(f1, 2)}
        print(split, name, out[name], flush=True)
    MODE.update(configs["fp32"])
    return out


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {s: run(s, dev) for s in ["intra", "inter"]}
    json.dump(res, open("ecg_results.json", "w"), indent=2)
