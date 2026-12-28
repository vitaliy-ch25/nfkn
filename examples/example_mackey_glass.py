"""
Iterated prediction of the chaotic Mackey-Glass time series (tau = 30) with a
single neuron, fitted in one step by the pseudoinverse. The data are downloaded
on the first run.
"""

import os
import zipfile
import matplotlib.pyplot as plt
import numpy as np
import torch
from nfkn import NFKN
from nfkn.solvers import fit_linear_layer
from sklearn.datasets import fetch_file

n_delays, n_train, n_test = 30, 3000, 2000

# Read data from the archived MATLAB code of the FCTA 2011 paper
file = fetch_file("https://zenodo.org/records/24889462/files/msfnn_matlab.zip",
                  sha256="de0627dad02817468d2f2b5db59203109c36b0efe21481631a786c0d89df4d92")
with zipfile.ZipFile(file) as archive, archive.open("msfnn_matlab/mgbig30.dat") as f:
    series = torch.tensor(np.loadtxt(f, max_rows=5200))

# Skip the first 100 values and collect the delayed inputs
series = series[100:]
rows = series.unfold(0, n_delays + 1, 1)[:n_train]
x, y = rows[:, :-1], rows[:, -1:]

# One neuron with 13 cubic MFs per input, plus 2 marginal ones, on a common range
net = NFKN([n_delays, 1], n_mfs=13, order=4)
layer = net.layers[0]
layer.set_ranges(torch.stack([rows.min(), rows.max()])[:, None].expand(2, n_delays))
fit_linear_layer(layer, layer.design(x), y, reg=0.0, pinv=True)

# Iterated prediction: every prediction becomes an input of the following ones
start = n_delays + n_train
actual = series[start : start + n_test]
values = series[start - n_delays : start].tolist()
with torch.no_grad():
    for _ in range(n_test):
        values.append(net(torch.tensor([values[-n_delays:]], dtype=torch.float64)).item())
predicted = torch.tensor(values[n_delays:])

# Print summary
print(f"Weights: {layer.weight.numel()}")
for n in (1000, 2000):
    rmse = ((predicted[:n] - actual[:n]) ** 2).mean().sqrt()
    print(f"NRMSE for {n} steps: {rmse / y.std():.4f}")

# Visualize results
plt.figure(figsize=(12, 3.5))
t = np.arange(n_test) + 100 + start + 1  # time indices in the original series
plt.plot(t, actual, "k", lw=1.5, label="Mackey-Glass series")
plt.plot(t, predicted, "--", c="#C1440E", lw=1.5, label="Iterated prediction")
plt.xlabel("Time step")
plt.ylabel("x(t)")
plt.margins(x=0)
plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)

# Save results
result_path = "./results/mackey_glass/"
os.makedirs(result_path, exist_ok=True)
plt.savefig(result_path + "mackey_glass.png", dpi=150, bbox_inches="tight")
plt.show()
