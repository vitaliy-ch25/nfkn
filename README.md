# nfkn

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25720814-blue)](https://doi.org/10.5281/zenodo.25720814)
[![arXiv](https://img.shields.io/badge/arXiv-2612.45126-b31b1b)](https://arxiv.org/abs/2612.45126)
[![Tests](https://github.com/vitaliy-ch25/nfkn/actions/workflows/tests.yml/badge.svg)](https://github.com/vitaliy-ch25/nfkn/actions/workflows/tests.yml)

Python package for **neuro-fuzzy Kolmogorov's networks (NFKN)**, a family of
networks with learnable univariate functions on their connections, in the
spirit of Kolmogorov-Arnold networks (KANs). Built on PyTorch, with a
scikit-learn interface.

## Overview

An NFKN is a stack of layers of **neo-fuzzy neurons**. Every connection is a
learnable univariate function, a *synapse*, built from B-spline membership
functions (MFs), and every node simply adds up its inputs. In KAN terminology,
it is a KAN without residual branch whose knots are shared by all neurons of a
layer. The relation is described in detail in a [technical note on arXiv](https://arxiv.org/abs/2612.45126).

There are **no activation functions in the nodes**, so deep networks are
less prone to saturation. The only exception is the output of a classifier:
logsig with a single output for two classes, softmax for three or more.

Each synapse is a small **fuzzy rule base**: every MF is the condition of one
rule, and its consequent is a constant (synapse order 0) or a linear function
of the input (synapse order 1, first-order Takagi-Sugeno).

`nfkn` is a personal hobby project, rooted in the author's research from 2004
to 2011: a reimplementation of the methods published in that period, extended by
current training methods. It is developed in the author's free time and is not
affiliated with any employer.

## Key Features

* **Flexible Architecture:** Any number of layers, from a single one upwards,
  with the number and order of the MFs set per layer or per input.
* **B-Spline MFs:** Orders 1 (box), 2 (triangular), 3 (quadratic) and
  4 (cubic), shared by all neurons of a layer.
* **Current and Classic Training:** AdamW with batch normalization and optional
  dropout, Rprop, and alternating least squares.
* **Tabular Data:** Missing values need no imputation, and categorical inputs
  need no one-hot encoding.
* **Reproducible Start:** Deterministic initialization by singular value
  decomposition (SVD), or random orthogonal weights.
* **Scikit-learn Compatible:** `NFKNRegressor` and `NFKNClassifier` work with
  pipelines, cross-validation and grid search.

## Installation

`nfkn` is available on [PyPI](https://pypi.org/project/nfkn/) and can be
installed with `pip`. However, installing directly into your system Python
environment without a virtual environment is discouraged, as it may cause
conflicts with other packages. The recommended approach is to use
[Miniforge](https://conda-forge.org/download/) as the package and environment
manager to create a dedicated virtual environment, as described below.

### Standard installation

Download file [`nfkn.yml`](https://github.com/vitaliy-ch25/nfkn/blob/main/nfkn.yml) to a
directory of your choice (`YOUR-DIRECTORY`). Navigate to the directory, create
and activate the conda environment:

```bash
cd YOUR-DIRECTORY
conda env create -f nfkn.yml
conda activate nfkn
```

The environment configuration file
[`nfkn.yml`](https://github.com/vitaliy-ch25/nfkn/blob/main/nfkn.yml) uses `conda-forge` as
the sole package channel for all supporting packages (`numpy`, `pytorch`,
`scikit-learn`, and `matplotlib` for the examples). `nfkn` itself is installed
from PyPI via `pip` as part of the environment setup.

### Developer installation

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

If you intend to follow the development closely or contribute to the package,
clone the repository first to a dedicated directory `YOUR-DIRECTORY`. Navigate
to it and clone the repository as follows:

```bash
cd YOUR-DIRECTORY
git clone https://github.com/vitaliy-ch25/nfkn.git
cd nfkn
```

Then create and activate the conda environment using the developer
configuration file [`nfkn-dev.yml`](https://github.com/vitaliy-ch25/nfkn/blob/main/nfkn-dev.yml),
which installs `nfkn` directly from the cloned directory in editable mode, and
`pytest` for the tests:

```bash
conda env create -f nfkn-dev.yml
conda activate nfkn
```

With an editable install, any changes to the source code in the cloned
directory take effect immediately without reinstalling the package.

</details>

## Updating

### Standard update

Download the latest [`nfkn.yml`](https://github.com/vitaliy-ch25/nfkn/blob/main/nfkn.yml) to
`YOUR-DIRECTORY`. Navigate to it and run the update command as follows:

```bash
cd YOUR-DIRECTORY
conda env update -f nfkn.yml --prune
```

This updates both the dependencies and `nfkn` itself to the latest released
version.

### Developer update

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

Navigate to the cloned repository directory and pull the latest version from
the main branch:

```bash
cd YOUR-DIRECTORY/nfkn
git pull
```

The editable install picks up the changes immediately. If dependencies in
[`nfkn-dev.yml`](https://github.com/vitaliy-ch25/nfkn/blob/main/nfkn-dev.yml)
have changed, also run:

```bash
conda env update -f nfkn-dev.yml --prune
```

This updates both the dependencies and the `nfkn` package itself to the latest
version.

</details>

## Getting Started

### Minimal example — regression with cross-validation

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import cross_val_score
from nfkn import NFKNRegressor

X, y = load_diabetes(return_X_y=True)

# Two hidden neurons, triangular MFs, alternating least squares
model = NFKNRegressor(hidden_layer_sizes=(2,), n_mfs=4, order=2,
                      method="als", weight_reg=1.0)
print(cross_val_score(model, X, y).mean())
```

### Classification with the default training method

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from nfkn import NFKNClassifier

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

model = NFKNClassifier(random_state=0).fit(X_train, y_train)
print(model.score(X_test, y_test))
print(model.predict_proba(X_test[:1]))
```

### Architecture per layer and per input

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

```python
import torch
from nfkn import NFKN, train

net = NFKN(
    [3, 4, 1],                   # 3 inputs, 4 hidden neurons, 1 output
    n_mfs=[[5, 7, None], 6],     # None: one box per category
    order=[[2, 4, 1], 2],
    synapse_order=[[0, 1, 0], 0],
)
x = torch.rand(200, 3, dtype=torch.float64)
x[:, 2] = torch.randint(0, 4, (200,))
y = torch.sin(6 * x[:, :1]) * x[:, 1:2] + x[:, 2:]
history = train(net, x, y, method="als", weight_reg=1e-3)
```

`n_mfs` is the number of MFs centered within the range of the input. Orders 3
and 4 add one marginal MF on each side.

</details>

## Examples

The scripts are in [./examples/](https://github.com/vitaliy-ch25/nfkn/blob/main/examples/). They generate their data or
download them on the first run into scikit-learn's data directory, see
[Data sources](#data-sources). Run the scripts e.g. by
`python examples/example_two_spirals.py`. Figures are saved under `./results/`.
The last digits of the results can differ slightly between computers and
package versions.

### Two spirals

A small network of 144 weights separates the two spirals without errors.

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

```python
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
                       batch_size=len(X))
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
```

Running this code contained in
[example_two_spirals.py](https://github.com/vitaliy-ch25/nfkn/blob/main/examples/example_two_spirals.py) produces the following text
output in the terminal

```text
Weights: 144, errors: 0 of 194
```

and the following figure. All points are in one batch and the initialization
is deterministic, so the result does not depend on a random seed. The number of
threads can still change rounding, and with it an occasional point.

![Example output](https://raw.githubusercontent.com/vitaliy-ch25/nfkn/main/assets/example_two_spirals.png)

</details>

### N-parity

A single hidden neuron and 3N + 1 weights solve the N-parity problem in one
least-squares step.

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

```python
"""
Solve the N-parity problem with a single hidden neuron and 3N + 1 weights in
one least-squares step.
"""

import torch
from nfkn import NFKN, train

for n in (2, 5, 10, 15):
    # All 2^N combinations of N bits, target: 1 if the number of ones is odd
    x = (torch.arange(2**n)[:, None] >> torch.arange(n) & 1).double()
    y = x.sum(1, keepdim=True) % 2

    # The hidden neuron starts as the sum of the bits, which takes the values
    # 0 to N; the output synapse has one triangular MF at each of them
    net = NFKN([n, 1, 1], n_mfs=[2, n + 1], order=2)
    train(net, x, y, method="rprop_ls", init="linear", epochs=1)

    errors = int(((net(x) > 0.5) != (y > 0.5)).sum())
    n_weights = sum(p.numel() for p in net.parameters())
    print(f"N = {n:2d}: {n_weights} weights, {errors} errors for {len(x)} patterns")
```

Running this code contained in
[example_n_parity.py](https://github.com/vitaliy-ch25/nfkn/blob/main/examples/example_n_parity.py) produces the following text
output in the terminal

```text
N =  2: 7 weights, 0 errors for 4 patterns
N =  5: 16 weights, 0 errors for 32 patterns
N = 10: 31 weights, 0 errors for 1024 patterns
N = 15: 46 weights, 0 errors for 32768 patterns
```

</details>

### Letter recognition

Classification of the 26 letters with 16,000 training and 4,000 test rows.

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

```python
"""
Classify the 26 letters of the UCI letter recognition data. The data are
downloaded on the first run, and the training takes a few minutes on a CPU.
"""

import numpy as np
from nfkn import NFKNClassifier
from sklearn.datasets import fetch_file

# Read data: the letter, followed by 16 features. This is the original file; the
# copy on OpenML has a different row order, which does not suit the usual split
file = fetch_file("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                  "letter-recognition/letter-recognition.data")
data = np.loadtxt(file, delimiter=",", dtype=str)
X, y = data[:, 1:].astype(float), data[:, 0]

# Usual split: the first 16,000 letters for training, the last 4,000 for testing
X_train, X_test, y_train, y_test = X[:16000], X[16000:], y[:16000], y[16000:]

model = NFKNClassifier((38, 38), n_mfs=[4, 7, 7], order=4, epochs=400, batch_size=256,
                       weight_reg=0.1, random_state=0)
model.fit(X_train, y_train)

# Print summary
n_weights = sum(p.numel() for p in model.network_.parameters())
print(f"Weights: {n_weights}")
print(f"Test error: {100 * (1 - model.score(X_test, y_test)):.2f}%")
```

Running this code contained in
[example_letters.py](https://github.com/vitaliy-ch25/nfkn/blob/main/examples/example_letters.py) produces the following text
output in the terminal

```text
Weights: 25536
Test error: 2.25%
```

Repeated runs with different values of `random_state` and on different
software versions gave test errors of 1.9 to 2.3%.

</details>

### Adult (census income)

A single layer for numeric, ordinal and nominal inputs with missing values.

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

```python
"""
Predict from census data whether a person earns more than $50,000 a year. The
data have numeric, ordinal and nominal inputs and missing values. They are
downloaded on the first run, and the training takes a few seconds on a CPU.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import torch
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
                       categorical_features=range(len(numeric), X.shape[1]), random_state=0)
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
    f = layer.synapse(i, torch.tensor(t)).detach().numpy()[:, 0]
    f = f - layer.synapse(i, torch.tensor(x)).detach().numpy().mean()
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
```

Running this code contained in
[example_adult.py](https://github.com/vitaliy-ch25/nfkn/blob/main/examples/example_adult.py) produces the following text
output in the terminal

```text
Weights: 315
Test error: 12.56%
Test AUC: 0.929
```

and the following figure. The network is a sum of one function per input, so
that the contribution of each input can be read directly. Categories with few
people, such as Armed-Forces, are estimated from very few examples.

![Example output](https://raw.githubusercontent.com/vitaliy-ch25/nfkn/main/assets/example_adult.png)

</details>

### Census-Income (KDD)

A two-layer network for 200,000 training examples with 40 mostly nominal inputs.

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

```python
"""
Predict from census data whether a person earns more than $50,000 a year, with
200,000 training examples. Most of the 40 inputs are nominal, and in four of them
half of the values are missing. The data are downloaded on the first run (10 MB).
The script takes about a minute on a CPU and needs 5 GB of memory.
"""

import csv
import io
import tarfile
import zipfile
import numpy as np
from nfkn import NFKNClassifier
from sklearn.datasets import fetch_file
from sklearn.metrics import average_precision_score, roc_auc_score

# Read data with the original split: 199,523 people for training, 99,762 for testing.
# The values of each column are replaced by the numbers 0, 1, 2, ...
file = fetch_file("https://archive.ics.uci.edu/static/public/117/census+income+kdd.zip")
values, codes, n_rows = [{} for _ in range(42)], [], []
with zipfile.ZipFile(file) as outer, tarfile.open(fileobj=outer.open("census.tar.gz")) as archive:
    for ending in (".data", ".test"):
        name = next(name for name in archive.getnames() if name.endswith(ending))
        for row in csv.reader(io.TextIOWrapper(archive.extractfile(name)), skipinitialspace=True):
            codes.append([v.setdefault(s, len(v)) for v, s in zip(values, row)])
        n_rows.append(len(codes))
codes, n = np.array(codes), n_rows[0]
y = codes[:, 41] == values[41]["50000+."]

# Numeric inputs: age, weeks worked, and the logarithms of hourly wage and dividends
columns = [np.array(list(values[i]), dtype=float)[codes[:, i]] for i in (0, 39, 5, 18)]
columns[2:] = [np.log10(1 + x) for x in columns[2:]]

# Nominal inputs are all others except the sampling weight (24). Particular capital
# gains and losses (16, 17) almost determine the income class, so that each amount
# gets an MF of its own, too
for i in set(range(41)) - {0, 39, 5, 18, 24}:
    columns.append(np.where(codes[:, i] == values[i].get("?", -1), np.nan, codes[:, i]))
X = np.stack(columns, 1)

model = NFKNClassifier((16,), n_mfs=5, order=4, epochs=20, batch_size=512, weight_reg=0.1,
                       dropout=0.3, categorical_features=range(4, X.shape[1]), random_state=0)
model.fit(X[:n], y[:n])

# Print summary
p = model.predict_proba(X[n:])[:, 1]
print(f"Weights: {sum(w.numel() for w in model.network_.parameters())}")
print(f"Test accuracy: {100 * np.mean((p > 0.5) == y[n:]):.2f}%")
print(f"Largest class: {100 * np.mean(~y[n:]):.2f}%")
print(f"Test AUC: {roc_auc_score(y[n:], p):.3f}")
print(f"Test average precision: {average_precision_score(y[n:], p):.3f}")
```

Running this code contained in
[example_census_income.py](https://github.com/vitaliy-ch25/nfkn/blob/main/examples/example_census_income.py) produces the following text
output in the terminal

```text
Weights: 12512
Test accuracy: 95.84%
Largest class: 93.80%
Test AUC: 0.956
Test average precision: 0.698
```

The classes are very unbalanced: always predicting the largest class already
gives an accuracy of 93.8%.

</details>

### Mackey-Glass time series (tau = 30)

Iterated prediction with a single neuron, as on the FCTA 2011 poster.

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

```python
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
```

Running this code contained in
[example_mackey_glass.py](https://github.com/vitaliy-ch25/nfkn/blob/main/examples/example_mackey_glass.py) produces the following text
output in the terminal

```text
Weights: 450
NRMSE for 1000 steps: 0.0039
NRMSE for 2000 steps: 0.8348
```

and the following figure. The series is chaotic: after about 1200 steps, the
prediction inevitably departs from it.

![Example output](https://raw.githubusercontent.com/vitaliy-ch25/nfkn/main/assets/example_mackey_glass.png)

</details>

### Santa Fe laser time series

Iterated prediction of the competition data set A with a two-layer network.

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

```python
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
model = NFKNRegressor((8,), n_mfs=[4, 9], order=4, method="rprop_ls", epochs=500)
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
```

Running this code contained in
[example_laser.py](https://github.com/vitaliy-ch25/nfkn/blob/main/examples/example_laser.py) produces the following text
output in the terminal

```text
Weights: 1528
NMSE for 100 steps: 0.033
```

and the following figure. As in the ESANN 2009 paper, the network structure was
chosen by its error on these 100 points. The result is sensitive to it: only a
few of about 300 structures predicted the collapse near step 1060 correctly.

![Example output](https://raw.githubusercontent.com/vitaliy-ch25/nfkn/main/assets/example_laser.png)

</details>

### Friedman regression problem

A readable network of 42 rules, trained by alternating least squares.

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

```python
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
                      weight_reg=0.01)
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
```

Running this code contained in
[example_friedman.py](https://github.com/vitaliy-ch25/nfkn/blob/main/examples/example_friedman.py) produces the following text
output in the terminal

```text
Weights: 102, rules: 42
Test R²: 0.951
```

and the following figure. Because of the noise, even the true function only
reaches an R² of 0.962 on these test data. The synapses of neuron 2 show the
structure of the problem: a parabola in x3, and nearly straight lines in x4 and
x5, about twice as steep for x4. The other two neurons mainly represent the
interaction of x1 and x2. Their shapes and the test R² (0.94 to 0.96) depend on
rounding and can differ between computers, while neuron 2 looks much the same.

![Example output](https://raw.githubusercontent.com/vitaliy-ch25/nfkn/main/assets/example_friedman.png)

</details>

### Data sources

The data are not part of this package. Please cite the original sources:

* **Two spirals:** Lang, K. J., & Witbrock, M. J. (1988). Learning to tell two
  spirals apart. Proceedings of the 1988 Connectionist Models Summer School,
  52-59.
* **Letter recognition** ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)):
  [Slate, D. (1991). Letter Recognition [Dataset]. UCI Machine Learning Repository.](https://doi.org/10.24432/C5ZP40)
* **Adult** ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)):
  [Becker, B., & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository.](https://doi.org/10.24432/C5XW20)
* **Census-Income (KDD)** ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)):
  [Census-Income (KDD) [Dataset] (2000). UCI Machine Learning Repository.](https://doi.org/10.24432/C5N30T)
* **Mackey-Glass:** [Mackey, M. C., & Glass, L. (1977). Oscillation and chaos in physiological control systems. Science, 197(4300), 287-289.](https://doi.org/10.1126/science.267326)
  The series is taken from the [archived MS-FNN code](https://doi.org/10.5281/zenodo.24889461).
* **Santa Fe laser:** Weigend, A. S., & Gershenfeld, N. A. (Eds.) (1994). Time
  Series Prediction: Forecasting the Future and Understanding the Past.
  Addison-Wesley; and
  [Huebner, U., Abraham, N. B., & Weiss, C. O. (1989). Dimensions and entropies of chaotic intensity pulsations in a single-mode far-infrared NH3 laser. Physical Review A, 40(11), 6354-6365.](https://doi.org/10.1103/PhysRevA.40.6354)
  The series is taken from [reservoirpy](https://github.com/reservoirpy/reservoirpy).
* **Friedman:** [Friedman, J. H. (1991). Multivariate adaptive regression splines. The Annals of Statistics, 19(1), 1-67.](https://doi.org/10.1214/aos/1176347963)

## Training Methods

| `method` | Hidden layers | Output layer | MFs of later layers | Suitable for |
|---|---|---|---|---|
| `"adamw"` (default) | AdamW | AdamW | mean ± 2σ (batch normalization) | all networks |
| `"rprop"` | Rprop | Rprop | current [min, max] | all networks |
| `"rprop_ls"` | Rprop | least squares | current [min, max] | linear outputs |
| `"als"` | least squares | least squares | [0, 1], weights rescaled | linear outputs, two layers |

The loss follows from the outputs: squared error for linear outputs,
cross-entropy for logsig and softmax. `NFKNClassifier` chooses the outputs that
fit the method.

* **AdamW** works on mini-batches with a one-cycle learning rate schedule.
  After training, the batch statistics are absorbed into the MF ranges, so the
  network contains no normalization layers. For very small data sets, a single
  batch with all rows (`batch_size` ≥ number of rows) can work much better.
* **Dropout** (`dropout`, AdamW only) drops hidden neurons: all synapses of a
  dropped neuron give zero output, as for a missing value.
* **Rprop** is PyTorch's implementation with an initial and largest step of 0.1.
* **ALS** requires triangular MFs and synapse order 0 in the output layer.
* **Regularization** (`weight_reg`, default 0, one value or one per layer) is
  the weight decay of AdamW and the ridge parameter of layers fitted by least
  squares. With `relative_ridge=True`, the ridge parameter is multiplied by the
  largest eigenvalue of the matrix. Layers trained by Rprop are not regularized.
* **Pseudoinverse** (`pinv=True`, for `"rprop_ls"` and `"als"`) solves the
  least-squares problems by `numpy.linalg.pinv` of the full matrix, without a
  ridge.
* **Initialization** (`init`) is `"svd"` (default), `"linear"` or
  `"orthogonal"`, one value or one per hidden layer. SVD provides only as many
  neurons as the MF matrix has independent columns. If a layer needs more, an
  error suggests fewer neurons, more MFs or `"orthogonal"`. `"linear"` is for
  layers with a single neuron, which then starts as the sum of its scaled
  inputs.

With linear outputs, a single layer is fitted in one step by
`method="rprop_ls"`.

## Things to Know

* **Extrapolation:** Outside the training range, synapses of order 0 are
  constant (with quadratic and cubic MFs they level off within one or two center
  spacings). In synapses of order 1, the linear consequents of the leftmost and
  rightmost MFs simply continue. The training data do not determine their slopes
  uniquely, so a trend at the edge is in general not continued, and outliers in
  new data can cause large errors. Extrapolate with care.
* **Missing values** give zero output of the synapse, which is not a neutral
  contribution. If they are expected in new data, they should also occur in the
  training data.
* **Unknown categories** are treated like missing values.
* **Classification with least squares** (`"rprop_ls"`, `"als"` or `loss="sse"`)
  gives scores, not probabilities. `predict_proba` requires cross-entropy.

## Scientific Foundations

If you use `nfkn` in your research, please cite the foundational publications
of the methods you use:

### Human-Readable

1. [Kolodyazhniy, V., & Bodyanskiy, Ye. (2004). Fuzzy Kolmogorov's Network. KES 2004, LNAI 3214, 764-771.](https://doi.org/10.1007/978-3-540-30133-2_100):
   two-layer network, alternating least squares.
2. [Bodyanskiy, Ye., Gorshkov, Ye., Kolodyazhniy, V., & Poyedyntseva, V. (2005). Neuro-fuzzy Kolmogorov's Network. ICANN 2005, LNCS 3697, 1-6.](https://doi.org/10.1007/11550907_1):
   gradient-based training of the hidden layer, least squares for the output
   layer.
3. [Kolodyazhniy, V., Klawonn, F., & Tschumitschew, K. (2007). A Neuro-Fuzzy Model for Dimensionality Reduction and its Application. IJUFKS, 15(5), 571-593.](https://doi.org/10.1142/S0218488507004881):
   SVD (PCA) initialization, rescaling to [0, 1].
4. [Kolodyazhniy, V. (2009). Spline-based neuro-fuzzy Kolmogorov's network for time series prediction. ESANN 2009, 153-158.](https://www.esann.org/sites/default/files/proceedings/legacy/es2009-137.pdf):
   B-spline MFs with marginal functions.
5. [Kolodyazhniy, V. (2011). Multilayer Spline-based Fuzzy Neural Network with Deterministic Initialization. FCTA 2011, 475-481.](https://doi.org/10.5220/0003652604750481):
   multilayer networks, linear initialization of layers with a single neuron,
   Rprop with moving knots, cross-entropy.

### BibTeX

<details markdown="1">
<summary><strong>Click to expand</strong></summary>

```bibtex
@inproceedings{kolodyazhniy2004,
  title={Fuzzy {K}olmogorov's Network},
  author={Kolodyazhniy, Vitaliy and Bodyanskiy, Yevgeniy},
  booktitle={Knowledge-Based Intelligent Information and Engineering
             Systems (KES 2004)},
  series={LNAI},
  volume={3214},
  pages={764--771},
  year={2004},
  publisher={Springer},
  doi={10.1007/978-3-540-30133-2_100}
}

@inproceedings{bodyanskiy2005,
  title={Neuro-fuzzy {K}olmogorov's Network},
  author={Bodyanskiy, Yevgeniy and Gorshkov, Yevgen and
          Kolodyazhniy, Vitaliy and Poyedyntseva, Valeriya},
  booktitle={Artificial Neural Networks: Formal Models and Their
             Applications (ICANN 2005)},
  series={LNCS},
  volume={3697},
  pages={1--6},
  year={2005},
  publisher={Springer},
  doi={10.1007/11550907_1}
}

@article{kolodyazhniy2007,
  title={A Neuro-Fuzzy Model for Dimensionality Reduction and its
         Application},
  author={Kolodyazhniy, Vitaliy and Klawonn, Frank and
          Tschumitschew, Katharina},
  journal={International Journal of Uncertainty, Fuzziness and
           Knowledge-Based Systems},
  volume={15},
  number={5},
  pages={571--593},
  year={2007},
  doi={10.1142/S0218488507004881}
}

@inproceedings{kolodyazhniy2009,
  title={Spline-based neuro-fuzzy {K}olmogorov's network for time series
         prediction},
  author={Kolodyazhniy, Vitaliy},
  booktitle={17th European Symposium on Artificial Neural Networks
             (ESANN 2009)},
  pages={153--158},
  year={2009}
}

@inproceedings{kolodyazhniy2011,
  title={Multilayer Spline-based Fuzzy Neural Network with Deterministic
         Initialization},
  author={Kolodyazhniy, Vitaliy},
  booktitle={International Conference on Fuzzy Computation Theory and
             Applications (FCTA 2011)},
  pages={475--481},
  year={2011},
  publisher={SciTePress},
  doi={10.5220/0003652604750481}
}
```

</details>

### Citing the package

To cite the package itself, please use the following reference with the version
you used:

```text
Kolodyazhniy, V. (2026). nfkn: Neuro-fuzzy Kolmogorov's networks in PyTorch
(Version x.y.z) [Computer software]. GitHub:
https://github.com/vitaliy-ch25/nfkn. DOI:
https://doi.org/10.5281/zenodo.25720814
```

The relation of these networks to KANs is described in

```text
Kolodyazhniy, V. (2026). Neuro-Fuzzy Kolmogorov's Network: Relation to
Kolmogorov-Arnold Networks and Open-Source Code. arXiv:2612.45126.
https://arxiv.org/abs/2612.45126
```

### Differences from the author's early publications

Not from the 2004-2011 publications above: training with AdamW, batch normalization and
dropout, orthogonal initialization, centered least squares, and synapses of
order 1.

## Tests

Run the tests from the repository root:

```bash
python -m pytest tests
```

They include scikit-learn's estimator checks. MF values, SVD initialization and
alternating least squares are compared with the original MATLAB code; the
reference files in `tests/data` were generated by
`tests/octave/make_reference.m`. Rprop differs from that code after the first
sign change of a gradient, because PyTorch then skips one step of the weight.

## Contributing

Bug reports, questions and suggestions are welcome, see
[CONTRIBUTING.md](https://github.com/vitaliy-ch25/nfkn/blob/main/CONTRIBUTING.md).

## Revision History

### [v0.1.1](https://github.com/vitaliy-ch25/nfkn/releases/tag/v0.1.1) - Installation from PyPI, DOI and new examples

- Installation from PyPI, with separate conda files for users (`nfkn.yml`) and
  developers (`nfkn-dev.yml`)
- Zenodo DOI, citation of the package and link to the technical note on arXiv
- New examples: Adult and Census-Income (KDD)
- Much less memory for large data: orthogonal and linear initialization,
  validation and prediction evaluate the MFs block by block

### [v0.1.0](https://github.com/vitaliy-ch25/nfkn/releases/tag/v0.1.0) - First public release

## License

MIT, see [LICENSE](https://github.com/vitaliy-ch25/nfkn/blob/main/LICENSE).
