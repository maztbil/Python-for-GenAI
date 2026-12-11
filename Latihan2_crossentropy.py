import numpy as np

def cross_entropy(pred, target_idx):
    """
    Args:
    pred: distribusi probabilitas prediksi, shape (vocab_size,)
    target_idx: indeks token yang benar (int)

    Returns:
    scalar loss
    """
    # Tambahkan epsilon kecil untuk hindari log(0)
    return -np.log(pred[target_idx] + 1e-10)


# =====================
# TEST
# =====================
pred_good = np.array([0.05, 0.05, 0.85, 0.03, 0.02])
pred_bad = np.array([0.20, 0.20, 0.30, 0.15, 0.15])

target = 2  # token benar ada di indeks 2

print(f"Loss (good): {cross_entropy(pred_good, target):.3f}")  # ≈ 0.163
print(f"Loss (bad): {cross_entropy(pred_bad, target):.3f}")   # ≈ 1.204