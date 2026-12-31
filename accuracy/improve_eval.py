"""
Software-only ways to run the professor's AIESAM8 (unchanged) on signed networks.
No change to the multiplier or the array; only how operands are quantized/encoded.

Variants (applied to every transformer matmul that uses AIESAM):
  sm_tensor : sign-magnitude, per-tensor scale (what was reported so far)
  sm_row    : sign-magnitude, per-row / per-channel scales
  sm_clip   : sign-magnitude, per-row scales with 99.9th-percentile clipping
  offset    : unsigned zero-point encoding (x_u = x_q + 128, 0..255) on the UNSIGNED
              AIESAM8; offset removed with exact row/column sums (host side).
              Bit-exact emulation of the professor's Verilog, incl. 8-bit approx_low.
"""
import json, sys, numpy as np, torch, torch.nn.functional as F
import accuracy_eval_prof as P
import ecg_eval as G

VARIANT = "sm_tensor"
DEV = "cuda"

# ---- bit-exact AIESAM8 lookup table (professor's Verilog, unsigned 8x8) ----
_A, _B = torch.meshgrid(torch.arange(256), torch.arange(256), indexing="ij")
_AH, _AL, _BH, _BL = _A >> 4, _A & 15, _B >> 4, _B & 15
_hi = ((_A >> 7) | (_A >> 6) | (_B >> 7) | (_B >> 6)) & 1
_eh = (_AH * _BH) & 255
_al = (_AH * _BL + _AL * _BH) & 255
LUT = torch.where(_hi == 1, ((_eh << 8) + (_al << 4)) & 65535, (_al << 4) & 65535).float().flatten().to(DEV)


def scale_of(x, dim, clip):
    a = x.abs()
    if clip:
        amax = torch.quantile(a.float().flatten(-2) if dim is None else a, 0.999,
                              dim=-1 if dim is None else dim, keepdim=True)
        if dim is None:
            amax = amax.unsqueeze(-1)
    else:
        amax = a.amax() if dim is None else a.amax(dim=dim, keepdim=True)
    return amax.clamp(min=1e-8) / 127.0


def q(x, s):
    return torch.clamp(torch.round(x / s), -127, 127)


def lut_matmul(au, bu):
    """sum_k AIESAM8(au[..., m, k], bu[..., k, n]) for unsigned 0..255 integer tensors."""
    au, bu = au.long(), bu.long()
    out = 0
    for k in range(au.shape[-1]):
        out = out + LUT[au[..., :, k, None] * 256 + bu[..., None, k, :]]
    return out


def approx_matmul(a, b):
    """a: (..., M, K) left operand, b: (..., K, N) right operand -> approx a @ b."""
    if VARIANT == "sm_tensor":
        sa, sb = scale_of(a, None, False), scale_of(b, None, False)
    else:
        clip = VARIANT == "sm_clip"
        sa, sb = scale_of(a, -1, clip), scale_of(b, -2, clip)
    qa, qb = q(a, sa), q(b, sb)
    if VARIANT == "offset":
        au, bu = qa + 128, qb + 128
        K = a.shape[-1]
        s = lut_matmul(au, bu)
        y = s - 128 * bu.sum(-2, keepdim=True) - 128 * au.sum(-1, keepdim=True) + 128 * 128 * K
    else:
        y = P.aiesam_op(qa, qb, lambda x, z: x @ z)
    return y * sa * sb


def qmm(a, b, mode):
    if mode != "aiesam":
        return G.__orig_qmm(a, b, mode)
    return approx_matmul(a, b)


def qlinear(x, lin, mode):
    if mode != "aiesam":
        return G.__orig_qlinear(x, lin, mode)
    return approx_matmul(x, lin.weight.t()) + lin.bias


G.__orig_qmm, G.__orig_qlinear = G.qmm, G.qlinear
G.qmm, G.qlinear = qmm, qlinear
