"""
Predict from census data whether a person earns more than $50,000 a year. The
data have numeric, ordinal and nominal inputs and missing values. They are
downloaded on the first run, and the training takes a few seconds on a CPU.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
from nfkn import NFKNClassifier
from sklearn.datasets import fetch_file
from sklearn.metrics import roc_auc_score

# Read data with the original split: 32,561 people for training, 16,281 for testing
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
train, test = (np.char.strip(np.loadtxt(fetch_file(url + name), delimiter=",", dtype=str,
                                        comments="|"))
               for name in ("adult.data", "adult.test"))
data = np.concatenate([train, test])
y = np.char.startswith(data[:, 14], ">50K")

# Education is used as an ordinal number, and the sampling weight is left out.
# Particular capital gains and losses almost determine the income class, so that
# each amount gets an MF of its own, as in the nominal inputs
numeric = {"Age": 0, "Education level (1 to 16)": 4, "Hours per week": 12}
nominal = {"Capital gain": 10, "Capital loss": 11, "Work class": 1, "Marital status": 5,
           "Occupation": 6, "Relationship": 7, "Race": 8, "Sex": 9, "Native country": 13}
columns, categories = [data[:, i].astype(float) for i in numeric.values()], {}
for name, i in nominal.items():
    categories[name], codes = np.unique(data[:, i], return_inverse=True)
    columns.append(np.where(data[:, i] == "?", np.nan, codes))  # missing values
X, n = np.stack(columns, 1), len(train)

# A single layer: the score is a sum of one function per input
model = NFKNClassifier((), n_mfs=5, order=4, epochs=30, batch_size=256, weight_reg=0.01,
                       categorical_features=range(len(numeric), X.shape[1]), device="auto",
                       dtype="float32", random_state=0, verbose=True)
model.fit(X[:n], y[:n])

# Print summary
n_weights = sum(p.numel() for p in model.network_.parameters())
print(f"Weights: {n_weights}")
print(f"Test error: {100 * (1 - model.score(X[n:], y[n:])):.2f}%")
print(f"Test AUC: {roc_auc_score(y[n:], model.predict_proba(X[n:])[:, 1]):.3f}")

# Visualize five synapses, centered on their mean over the training data
names = list(numeric) + list(nominal)
layer = model.network_.layers[0]
fig, axes = plt.subplots(1, 5, figsize=(15, 4.2), layout="constrained",
                         gridspec_kw={"width_ratios": [1, 1, 1, 1.1, 1.1]})
for ax, name in zip(axes, [*numeric, "Marital status", "Occupation"]):
    i = names.index(name)
    x = X[:n, i][~np.isnan(X[:n, i])]
    t = np.linspace(x.min(), x.max(), 200) if name in numeric else np.unique(x)
    f = layer.synapse(i, t).cpu().numpy()[:, 0]
    f = f - layer.synapse(i, x).cpu().numpy().mean()
    if name in numeric:
        ax.plot(t, f, color="#0B3C5D", linewidth=2)
        ax.axhline(0, color="0.7", linewidth=0.8)
        ax.set(xlabel=name, ylim=(-3.2, 2.2))
        ax.margins(x=0)
    else:
        order = np.argsort(f)
        ax.barh(categories[name][t[order].astype(int)], f[order], color="#0B3C5D")
        ax.axvline(0, color="0.7", linewidth=0.8)
        ax.set(title=name, xlabel="Contribution to the score")
axes[0].set_ylabel("Contribution to the score")

# Save results
result_path = "./results/adult/"
os.makedirs(result_path, exist_ok=True)
plt.savefig(result_path + "adult.png", dpi=150)
plt.show()
