"""Dump real Q x K^T operand streams from pretrained BoTNet (one ImageNetV2 image)
for gate-level power simulation of a 4x4 output-stationary tile.
Each line = one clock: 4 bytes of col_a (Q rows i0..i0+3 at index k) then 4 bytes of row_b (K^T cols j0..j0+3 at k).
Two encodings: offset (x+128, used for the accuracy results) and sign-magnitude abs(x)."""
import os, sys, torch, timm
from torchvision import datasets
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import accuracy_eval as E, improve_eval as I

CAP = []
def mm(a, b):
    if not CAP:
        CAP.append((a.reshape(-1, *a.shape[-2:])[0].float().cpu(), b.reshape(-1, *b.shape[-2:])[0].float().cpu()))
    qa, sa = E.quant(a); qb, sb = E.quant(b); return (qa @ qb) * sa * sb
E.q_matmul = mm

m = timm.create_model("botnet26t_256.c1_in1k", pretrained=True).eval()
tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))
ds = datasets.ImageFolder(sys.argv[1], transform=tf)
E.MODE = "int8"
with torch.no_grad():
    m(ds[0][0][None])
a, b = CAP[0]                                   # a: (M, K), b: (K, N)
qa = I.q(a, I.scale_of(a, -1, False)).long()
qb = I.q(b, I.scale_of(b, -2, False)).long()
M, K = qa.shape; N = qb.shape[1]
print("Q", tuple(qa.shape), "K^T", tuple(qb.shape))
out = os.path.dirname(os.path.abspath(__file__))
for enc, f in (("offset", lambda x: x + 128), ("signmag", lambda x: x.abs())):
    ua, ub = f(qa), f(qb)
    lines = []
    for i0 in range(0, M, 4):
        for j0 in range(0, N, 4):
            for k in range(K):
                lines.append("".join(f"{int(v):02x}" for v in ua[i0:i0+4, k]) +
                             "".join(f"{int(v):02x}" for v in ub[k, j0:j0+4]))
            if len(lines) >= 4096: break
        if len(lines) >= 4096: break
    lines = lines[:4096]
    open(os.path.join(out, f"trace_{enc}.hex"), "w").write("\n".join(lines) + "\n")
    low = sum(1 for L in lines for p in range(4) for q in range(4)
              if int(L[2*p:2*p+2], 16) < 64 and int(L[8+2*q:10+2*q], 16) < 64) / (16 * len(lines))
    print(enc, "cycles", len(lines), "gated pair fraction", round(100 * low, 2), "%")
