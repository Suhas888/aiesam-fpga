import json, os, numpy as np, torch, torch.nn.functional as F
from sklearn.model_selection import train_test_split
import improve_eval as I          # patches ecg_eval's datapath
import ecg_eval as G, har_eval as H

dev = "cuda"


def train(model, Xtr, Ytr, epochs, bs, sched=False):
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs) if sched else None
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    G.MODE.update(proj="fp32", qk="fp32", av="fp32", mlp="fp32")
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(Xt[idx].to(dev)), Yt[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        if sch: sch.step()
    return model


def get_models():
    torch.manual_seed(0); np.random.seed(0)
    Xtr, Ytr = H.load("train"); Xte, Yte = H.load("test")
    mu, sd = Xtr.mean((0, 2), keepdims=True), Xtr.std((0, 2), keepdims=True)
    har = (H.HART().to(dev), (Xtr - mu) / sd, Ytr, (Xte - mu) / sd, Yte)
    if os.path.exists("har_model.pt"):
        har[0].load_state_dict(torch.load("har_model.pt"))
    else:
        train(har[0], har[1], har[2], 60, 128, sched=True); torch.save(har[0].state_dict(), "har_model.pt")

    torch.manual_seed(0); np.random.seed(0)
    recs = sorted({f[:3] for f in os.listdir(G.DB) if f.endswith(".dat")} - G.PACED)
    X, Y = G.load(recs)
    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=0)
    ecg = (G.ECGT().to(dev), Xtr, Ytr, Xte, Yte)
    if os.path.exists("ecg_model.pt"):
        ecg[0].load_state_dict(torch.load("ecg_model.pt"))
    else:
        train(ecg[0], Xtr, Ytr, 30, 256); torch.save(ecg[0].state_dict(), "ecg_model.pt")
    return {"HAR": har, "ECG": ecg}


CONFIGS = {
    "int8_exact": dict(proj="int8", qk="int8", av="int8", mlp="int8"),
    "aiesam_qk":  dict(proj="int8", qk="aiesam", av="int8", mlp="int8"),
    "aiesam_all": dict(proj="aiesam", qk="aiesam", av="aiesam", mlp="aiesam"),
}

if __name__ == "__main__":
    models = get_models()
    res = {}
    for app, (m, _, _, Xte, Yte) in models.items():
        ev = H.evaluate if app == "HAR" else G.evaluate
        G.MODE.update(CONFIGS["int8_exact"])
        res[(app, "int8_exact")] = ev(m, Xte, Yte, dev)
        print(app, "int8_exact", res[(app, "int8_exact")], flush=True)
        for var in ["sm_tensor", "sm_row", "sm_clip", "offset"]:
            I.VARIANT = var
            for cfg in ["aiesam_qk", "aiesam_all"]:
                G.MODE.update(CONFIGS[cfg])
                r = ev(m, Xte, Yte, dev)
                res[(app, var, cfg)] = r
                print(app, var, cfg, r, flush=True)
    json.dump({" | ".join(k): v for k, v in res.items()}, open("improve_results.json", "w"), indent=2, default=float)
