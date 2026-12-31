import numpy as np

np.random.seed(42)
N = 1000000

# Simulate sparse activation tensor A (Post-GELU/Softmax)
A_float = np.random.exponential(scale=10.0, size=N) * np.random.choice([-1, 1], p=[0.2, 0.8], size=N)
A_int = np.clip(np.round(A_float), -128, 127).astype(np.int32)

# Simulate weights B (Normal distribution)
B_float = np.random.normal(loc=0.0, scale=15.0, size=N)
B_int = np.clip(np.round(B_float), -128, 127).astype(np.int32)

# Convert to unsigned to extract bits
A_uint = np.where(A_int < 0, A_int + 256, A_int).astype(np.uint8)
B_uint = np.where(B_int < 0, B_int + 256, B_int).astype(np.uint8)

A7 = (A_uint >> 7) & 1
A6 = (A_uint >> 6) & 1
B7 = (B_uint >> 7) & 1
B6 = (B_uint >> 6) & 1

high_imp = A7 | A6 | B7 | B6

exact_out = A_int * B_int
aiesam_out = np.where(high_imp == 1, exact_out, 0)

bypassed_count = np.sum(high_imp == 0)
percentage_bypassed = (bypassed_count / N) * 100

error = np.abs(exact_out - aiesam_out)
mae = np.mean(error)
mse = np.mean(error**2)
nmed = mae / (127 * 127)

print(f"Total Operations: {N}")
print(f"Percentage Gated (Bypassed): {percentage_bypassed:.2f}%")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Normalized Mean Error Distance (NMED): {nmed:.4f}")
