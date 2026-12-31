"""
BoTNet / ImageNetV2 accuracy with the professor's AIESAM8 multiplier, unchanged:

    high_imp   = A7 | A6 | B7 | B6
    exact_high = AH*BH                (AH, AL, BH, BL = unsigned nibbles)
    approx_low = AH*BL + AL*BH        (8-bit)
    P = high_imp ? (exact_high<<8) + (approx_low<<4) : (approx_low<<4)

AIESAM8 is unsigned, so signed INT8 operands are applied in sign-magnitude
form: P(a,b) = sign(a)*sign(b) * AIESAM8(|a|, |b|), with |x| <= 127.
(For |x| <= 127, AH <= 7, so approx_low <= 210 and never overflows 8 bits.)

Because high_imp = 1 - lowA*lowB  (low = |x| < 64), the product is bilinear:
    P = 256*(sH_a sH_b - sHl_a sHl_b) + 16*(sH_a sL_b + sL_a sH_b)
with sH = sign*AH, sL = sign*AL, sHl = sign*AH*low, so whole matrix products
are emulated exactly with ordinary matmuls / 1x1 convolutions.
"""
import json, time, torch, torch.nn.functional as F
import accuracy_eval as E

STATS = {"total": 0.0, "gated": 0.0}


def quant(x, dim=None):
    amax = x.abs().amax() if dim is None else x.abs().amax(dim=dim, keepdim=True)
    s = amax.clamp(min=1e-8) / 127.0
    return torch.clamp(torch.round(x / s), -127, 127), s


def parts(q):
    sg, m = torch.sign(q), q.abs()
    H, L = torch.div(m, 16, rounding_mode="floor"), torch.remainder(m, 16)
    low = (m < 64).to(q.dtype)
    return sg * H, sg * L, sg * H * low, low


def aiesam_op(qa, qb, op):
    Ha, La, Hla, la = parts(qa)
    Hb, Lb, Hlb, lb = parts(qb)
    STATS["gated"] += op(la, lb).sum().item()
    STATS["total"] += op(torch.ones_like(la), torch.ones_like(lb)).sum().item()
    return 256 * (op(Ha, Hb) - op(Hla, Hlb)) + 16 * (op(Ha, Lb) + op(La, Hb))


def q_matmul(a, b):
    if E.MODE == "fp32":
        return a @ b
    qa, sa = quant(a); qb, sb = quant(b)
    y = qa @ qb if E.MODE == "int8" else aiesam_op(qa, qb, lambda x, z: x @ z)
    return y * sa * sb


def q_conv1x1(x, conv):
    if E.MODE == "fp32":
        return conv(x)
    qx, sx = quant(x); qw, sw = quant(conv.weight, dim=(1, 2, 3))
    y = F.conv2d(qx, qw) if E.MODE == "int8" else aiesam_op(qw, qx, lambda w, z: F.conv2d(z, w))
    y = y * sx * sw.view(1, -1, 1, 1)
    if conv.bias is not None:
        y = y + conv.bias.view(1, -1, 1, 1)
    return y


E.q_matmul, E.q_conv1x1 = q_matmul, q_conv1x1
E.STATS = STATS

if __name__ == "__main__":
    E.main()
    import shutil; shutil.move("accuracy_results.json", "accuracy_results_prof.json")
