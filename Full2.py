import numpy as np

# =========================
# LATIHAN 1: SOFTMAX
# =========================
def softmax(z, temperature=1.0):
    z_scaled = z / temperature
    z_shifted = z_scaled - np.max(z_scaled)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z)


# =========================
# LATIHAN 2: CROSS ENTROPY
# =========================
def cross_entropy(pred, target_idx):
    return -np.log(pred[target_idx] + 1e-10)


# =========================
# LATIHAN 3: GRADIENT DESCENT
# =========================
def f(x):
    return x**2 - 4*x + 5

def grad_f(x):
    return 2*x - 4


# =========================
# TEST 1: SOFTMAX
# =========================
print("=== SOFTMAX ===")
logits = np.array([2.0, 1.0, 0.5, -0.5, -1.0])

print("T=1.0:", softmax(logits, 1.0))
print("T=0.5:", softmax(logits, 0.5))
print("T=2.0:", softmax(logits, 2.0))


# =========================
# TEST 2: CROSS ENTROPY
# =========================
print("\n=== CROSS ENTROPY ===")

pred_good = np.array([0.05, 0.05, 0.85, 0.03, 0.02])
pred_bad = np.array([0.20, 0.20, 0.30, 0.15, 0.15])

target = 2

print(f"Loss (good): {cross_entropy(pred_good, target):.3f}")
print(f"Loss (bad): {cross_entropy(pred_bad, target):.3f}")


# =========================
# TEST 3: GRADIENT DESCENT
# =========================
print("\n=== GRADIENT DESCENT ===")

x = 10.0
lr = 0.1

for step in range(50):
    g = grad_f(x)
    x = x - lr * g

    if step % 10 == 0:
        print(f"Step {step}: x={x:.4f}, f(x)={f(x):.4f}")

print(f"\nFinal: x ≈ {x:.4f}, f(x) ≈ {f(x):.4f}")