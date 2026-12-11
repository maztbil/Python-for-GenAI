def f(x):
    return x**2 - 4*x + 5

def grad_f(x):
    return 2*x - 4  # turunan analitis

# Gradient descent loop
x = 10.0  # initial value
lr = 0.1  # learning rate
history = []

for step in range(50):
    g = grad_f(x)
    x = x - lr * g
    history.append((step, x, f(x)))

    if step % 10 == 0:
        print(f"Step {step}: x={x:.4f}, f(x)={f(x):.4f}")

# Minimum analitis: x*=2, f(x*)=1
# Output akan konvergen ke nilai ini