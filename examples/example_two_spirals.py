"""
Separate the two spirals with a small network of 144 weights and plot the
decision regions.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
from nfkn import NFKNClassifier

# Generate the 97 points of each spiral, three turns around the origin
k = np.arange(97)
angle, radius = np.pi * k / 16, 0.5 + k / 16
spiral = np.stack([radius * np.cos(angle), radius * np.sin(angle)], 1)
X, y = np.vstack([spiral, -spiral]), np.repeat([-1, 1], 97)

# Two hidden layers with 4 neurons each, cubic MFs, all points in one batch
model = NFKNClassifier((4, 4), n_mfs=[4, 3, 2], order=4, epochs=500, lr=0.2,
                       batch_size=len(X), verbose=True)
model.fit(X, y)

# Print summary
n_weights = sum(p.numel() for p in model.network_.parameters())
print(f"Weights: {n_weights}, errors: {(model.predict(X) != y).sum()} of {len(y)}")

# Visualize the decision regions
t = np.linspace(-6.6, 6.6, 300)
grid = np.stack(np.meshgrid(t, t), -1)
p = model.predict_proba(grid.reshape(-1, 2))[:, 1].reshape(300, 300)

plt.figure(figsize=(5, 5))
plt.contourf(t, t, p, [0, 0.5, 1], colors=["white", "#A9CBE3"])
for label, marker, color in ((-1, "^", "#C1440E"), (1, "o", "#0B3C5D")):
    plt.scatter(*X[y == label].T, s=12, marker=marker, c=color, label=f"Class {label:+d}")
plt.axis("equal")
plt.xlabel("$x_1$")
plt.ylabel("$x_2$")
plt.title(f"Two spirals, {n_weights} weights")
plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncols=2, frameon=False)

# Save results
result_path = "./results/two_spirals/"
os.makedirs(result_path, exist_ok=True)
plt.savefig(result_path + "two_spirals.png", dpi=150, bbox_inches="tight")
plt.show()
