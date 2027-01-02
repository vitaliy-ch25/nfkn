"""
Iterated prediction of the Santa Fe laser time series (competition data set A):
training on the first 1000 points, prediction of the next 100. The data are
downloaded on the first run.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
from nfkn import NFKNRegressor
from sklearn.datasets import fetch_file

n_delays, n_train, n_test = 30, 1000, 100

# Read data from the repository of the package reservoirpy
file = fetch_file("https://raw.githubusercontent.com/reservoirpy/reservoirpy/v0.4.3/"
                  "reservoirpy/datasets/santafe_laser.npy",
                  sha256="8c07281200935596f8e28bc94e1bb25e9964ab7d7f63c5e27ac87b810ac3b33a")
series = np.load(file).ravel()[: n_train + n_test].astype(float)

# Collect the delayed inputs of the training points
rows = np.lib.stride_tricks.sliding_window_view(series[:n_train], n_delays + 1)

# Hidden layer trained by Rprop, output layer by least squares, cubic MFs
model = NFKNRegressor((8,), n_mfs=[4, 9], order=4, method="rprop_ls", epochs=500,
                      verbose=True)
model.fit(rows[:, :-1], rows[:, -1])

# Iterated prediction: every prediction becomes an input of the following ones
values = list(series[n_train - n_delays : n_train])
for _ in range(n_test):
    values.append(model.predict([values[-n_delays:]])[0])
actual, predicted = series[n_train:], np.array(values[n_delays:])

# Print summary
nmse = ((predicted - actual) ** 2).mean() / actual.var()
print(f"Weights: {sum(p.numel() for p in model.network_.parameters())}")
print(f"NMSE for {n_test} steps: {nmse:.3f}")

# Visualize results
t = np.arange(n_train + 1, n_train + n_test + 1)
plt.figure(figsize=(12, 3.5))
plt.plot(t, actual, "k", lw=1.5, label="Laser series")
plt.plot(t, predicted, "--", c="#C1440E", lw=1.5, label="Iterated prediction")
plt.xlabel("Time step")
plt.ylabel("Intensity")
plt.margins(x=0)
plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)

# Save results
result_path = "./results/laser/"
os.makedirs(result_path, exist_ok=True)
plt.savefig(result_path + "laser.png", dpi=150, bbox_inches="tight")
plt.show()
