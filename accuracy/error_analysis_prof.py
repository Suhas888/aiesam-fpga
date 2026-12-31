"""Error metrics of the professor's AIESAM8 (bit-exact, unchanged).
1) Exhaustive over all 65,536 unsigned 8-bit pairs (standard multiplier metrics).
2) Same synthetic operand distribution as aiesam_sim.py, applied in sign-magnitude form."""
import numpy as np
def aiesam8(A, B):
    AH, AL, BH, BL = A >> 4, A & 15, B >> 4, B & 15
    hi = ((A >> 7) | (A >> 6) | (B >> 7) | (B >> 6)) & 1
    eh = (AH * BH) & 255
    al = (AH * BL + AL * BH) & 255
    return np.where(hi == 1, ((eh << 8) + (al << 4)) & 65535, (al << 4) & 65535)

A, B = np.meshgrid(np.arange(256), np.arange(256)); A, B = A.ravel(), B.ravel()
ex = A * B; ap = aiesam8(A, B); ed = np.abs(ex - ap)
nz = ex > 0
print("== Exhaustive unsigned 8x8 (65,536 pairs)")
print(f"low-importance mode (high_imp=0): {100*np.mean(((A|B)>>6)==0):.2f}% of pairs")
print(f"MED  = {ed.mean():.2f}")
print(f"NMED = {ed.mean()/(255*255):.4f}")
print(f"MRED = {100*np.mean(ed[nz]/ex[nz]):.2f}%")
print(f"max ED = {ed.max()}  |  error rate = {100*np.mean(ed>0):.2f}%")

np.random.seed(42); N = 1000000
a = np.random.exponential(10.0, N) * np.random.choice([-1, 1], p=[0.2, 0.8], size=N)
a = np.clip(np.round(a), -127, 127).astype(np.int64)
b = np.clip(np.round(np.random.normal(0, 15, N)), -127, 127).astype(np.int64)
ex = a * b
ap = np.sign(a) * np.sign(b) * aiesam8(np.abs(a), np.abs(b))
ed = np.abs(ex - ap); nz = ex != 0
print("== Synthetic post-GELU x weight distribution (1,000,000 pairs, sign-magnitude)")
print(f"low-importance mode: {100*np.mean((np.abs(a)<64)&(np.abs(b)<64)):.2f}% of pairs")
print(f"MAE  = {ed.mean():.2f}")
print(f"NMED = {ed.mean()/(127*127):.4f}")
print(f"MRED = {100*np.mean(ed[nz]/np.abs(ex[nz])):.2f}%")
