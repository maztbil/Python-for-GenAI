import numpy as np

def softmax(z, temperature=1.0):
    """
    Args:
    z: array of logits, shape (n,)
    temperature: float, kontrol ketajaman distribusi
    Returns:
    distribusi probabilitas, shape (n,), sum = 1
    """
    z_scaled = z / temperature
    # Trick stabilitas: kurangi max untuk hindari overflow
    z_shifted = z_scaled - np.max(z_scaled)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z)

# Test
logits = np.array([2.0, 1.0, 0.5, -0.5, -1.0])

print("T=1.0:", softmax(logits, 1.0))
print("T=0.5:", softmax(logits, 0.5))  # Lebih tajam
print("T=2.0:", softmax(logits, 2.0))  # Lebih merata