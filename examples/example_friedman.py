"""
Fit a small network to the Friedman regression problem by alternating least
squares and plot the synapses of its hidden layer.
"""

import os
import matplotlib.pyplot as plt
import torch
from nfkn import NFKNRegressor
from sklearn.datasets import make_friedman1
from sklearn.model_selection import train_test_split

# y = 10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4 + 5 x5 + noise
X, y = make_friedman1(1000, n_features=5, noise=1.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# Three hidden neurons; cubic MFs in the hidden layer, triangular ones in the
# output layer, as required for alternating least squares
model = NFKNRegressor((3,), n_mfs=4, order=[4, 2], method="als", epochs=50,
                      weight_reg=0.01, verbose=True)
model.fit(X_train, y_train)

# Print summary
n_weights = sum(p.numel() for p in model.network_.parameters())
print(f"Weights: {n_weights}, rules: {model.network_.n_rules}")
print(f"Test R²: {model.score(X_test, y_test):.3f}")

# Visualize the synapses, one line per hidden neuron
layer = model.network_.layers[0]
t = torch.linspace(0, 1, 200, dtype=torch.float64)
fig, axes = plt.subplots(1, 5, figsize=(12, 3), sharey=True, layout="constrained")
for i, ax in enumerate(axes):
    f = layer.synapse(i, t).detach()
    lines = ax.plot(t, f - f.mean(0))
    for line, style, color in zip(lines, ("-", "--", ":"), ("#0B3C5D", "#C1440E", "#5B8E2D")):
        line.set(linestyle=style, color=color, linewidth=2)
    ax.set_xlabel(f"$x_{i + 1}$")
    ax.margins(x=0)
axes[0].set_ylabel("Synapse output (centered)")
fig.legend(lines, ["Neuron 1", "Neuron 2", "Neuron 3"], loc="outside upper center",
           ncols=3, frameon=False)

# Save results
result_path = "./results/friedman/"
os.makedirs(result_path, exist_ok=True)
plt.savefig(result_path + "friedman.png", dpi=150)
plt.show()
