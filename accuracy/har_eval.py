"""
Human activity recognition (UCI HAR, 6 classes, raw 9-channel inertial signals,
official subject-independent train/test split) with a small MHSA transformer,
evaluated with exact INT8 and with the professor's AIESAM8 multiplier
(unchanged, bit-exact emulation; same datapath code as ecg_eval.py).
"""
import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
import ecg_eval as G                     # reuses MODE, qmm, qlinear, Block

ROOT = "har_data/UCI HAR Dataset/"
SIG = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y",
       "body_gyro_z", "total_acc_x", "total_acc_y", "total_acc_z"]


def load(split):
    X = np.stack([np.loadtxt(f"{ROOT}{split}/Inertial Signals/{s}_{split}.txt") for s in SIG], 1)
    y = np.loadtxt(f"{ROOT}{split}/y_{split}.txt").astype(int) - 1
    return X.astype(np.float32), y


class HART(nn.Module):
    def __init__(s, d=64, h=4, L=2, patch=8, T=128, C=9):
        super().__init__()
        s.emb = nn.Conv1d(C, d, patch, patch)
        s.cls = nn.Parameter(torch.zeros(1, 1, d))
        s.pos = nn.Parameter(torch.randn(1, T // patch + 1, d) * 0.02)
        s.blocks = nn.ModuleList([G.Block(d, h) for _ in range(L)])
        s.norm, s.head = nn.LayerNorm(d), nn.Linear(d, 6)

    def forward(s, x):
        x = s.emb(x).transpose(1, 2)
        x = torch.cat([s.cls.expand(len(x), -1, -1), x], 1) + s.pos
        for b in s.blocks:
            x = b(x)
        return s.head(s.norm(x[:, 0]))


def evaluate(model, X, Y, dev):
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(torch.from_numpy(X[i:i + 1024]).to(dev)).argmax(1).cpu()
                       for i in range(0, len(X), 1024)]).numpy()
    return round(100 * (p == Y).mean(), 2), round(100 * f1_score(Y, p, average="macro"), 2)


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); np.random.seed(0)
    Xtr, Ytr = load("train"); Xte, Yte = load("test")
    mu, sd = Xtr.mean((0, 2), keepdims=True), Xtr.std((0, 2), keepdims=True)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    model = HART().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 60)
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    for ep in range(60):
        model.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(model(Xt[idx].to(dev)), Yt[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    out = {"train_windows": int(len(Ytr)), "test_windows": int(len(Yte))}
    configs = {
        "fp32":               dict(proj="fp32", qk="fp32", av="fp32", mlp="fp32"),
        "int8_all":           dict(proj="int8", qk="int8", av="int8", mlp="int8"),
        "aiesam_qk":          dict(proj="int8", qk="aiesam", av="int8", mlp="int8"),
        "aiesam_mhsa":        dict(proj="aiesam", qk="aiesam", av="aiesam", mlp="int8"),
        "aiesam_all_matmuls": dict(proj="aiesam", qk="aiesam", av="aiesam", mlp="aiesam"),
    }
    for name, cfg in configs.items():
        G.MODE.update(cfg)
        acc, f1 = evaluate(model, Xte, Yte, dev)
        out[name] = {"acc": acc, "macro_f1": f1}
        print(name, out[name], flush=True)
    json.dump(out, open("har_results.json", "w"), indent=2)
