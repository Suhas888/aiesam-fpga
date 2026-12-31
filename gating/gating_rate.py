"""How often does the AIESAM gate (high_imp = 0) actually trigger on Q x K^T?
Measured for the offset encoding (used for the accuracy results) and for
sign-magnitude per-row encoding (where |x| is fed to the multiplier).
low-importance pair  <=>  both multiplier inputs < 64."""
import json, sys, torch, timm
from torchvision import datasets
import improve_eval as I

STAT = {}

def count(a, b, var):
    if var == "offset":
        ua, ub = I.q(a, I.scale_of(a, -1, False)) + 128, I.q(b, I.scale_of(b, -2, False)) + 128
    else:
        ua, ub = I.q(a, I.scale_of(a, -1, False)).abs(), I.q(b, I.scale_of(b, -2, False)).abs()
    la, lb = (ua < 64).double(), (ub < 64).double()
    low = (la.sum(-2) * lb.sum(-1)).sum().item()          # sum_k #rows(a<64) * #cols(b<64)
    tot = la.shape[-2] * lb.shape[-1] * la.shape[-1] * (la.numel() // (la.shape[-2] * la.shape[-1]))
    s = STAT.setdefault(var, [0.0, 0.0]); s[0] += low; s[1] += tot

def hook_qk(a, b):
    for v in ("offset", "sm_row"):
        count(a, b, v)

def report(name):
    out = {v: {"pairs": int(t), "gated_pairs": int(l), "gated_pct": 100 * l / t} for v, (l, t) in STAT.items()}
    print(name, out, flush=True)
    return out

res = {}
if __name__ == "__main__":
    # ---- ECG and HAR ----
    import ecg_eval as G, har_eval as H, improve_run as R
    orig = G.qmm
    def qmm(a, b, mode):
        if mode == "aiesam":
            hook_qk(a, b)
        return orig(a, b, mode)
    G.qmm = qmm
    models = R.get_models()
    for app, (m, _, _, Xte, Yte) in models.items():
        STAT.clear(); I.VARIANT = "offset"
        G.MODE.update(proj="int8", qk="aiesam", av="int8", mlp="int8")
        (H.evaluate if app == "HAR" else G.evaluate)(m, Xte, Yte, "cuda")
        res[app] = report(app)
    # ---- BoTNet (2,000-image subset) ----
    import accuracy_eval as E, botnet_improve as B
    site = {"n": 0}
    def mm(a, b):
        s = site["n"]; site["n"] ^= 1
        if s == 0:
            hook_qk(a, b)
        qa, sa = E.quant(a); qb, sb = E.quant(b); return (qa @ qb) * sa * sb
    E.q_matmul = mm
    m = timm.create_model("botnet26t_256.c1_in1k", pretrained=True).eval().cuda()
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))
    ds = datasets.ImageFolder("acc_data/imagenetv2-matched-frequency-format-val", transform=tf)
    ds.samples = [(p, int(ds.classes[t])) for p, t in ds.samples][::5]
    dl = torch.utils.data.DataLoader(ds, batch_size=50, num_workers=4)
    STAT.clear(); E.MODE = "int8"
    with torch.no_grad():
        for x, _ in dl:
            site["n"] = 0; m(x.cuda())
    res["BoT"] = report("BoT (2,000 images)")
    json.dump(res, open("gating_rate_results.json", "w"), indent=2)
