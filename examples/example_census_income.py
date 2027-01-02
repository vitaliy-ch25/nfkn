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
                       dropout=0.3, categorical_features=range(4, X.shape[1]), device="auto",
                       dtype="float32", random_state=0, verbose=True)
model.fit(X[:n], y[:n])

# Print summary
p = model.predict_proba(X[n:])[:, 1]
print(f"Weights: {sum(w.numel() for w in model.network_.parameters())}")
print(f"Test accuracy: {100 * np.mean((p > 0.5) == y[n:]):.2f}%")
print(f"Largest class: {100 * np.mean(~y[n:]):.2f}%")
print(f"Test AUC: {roc_auc_score(y[n:], p):.3f}")
print(f"Test average precision: {average_precision_score(y[n:], p):.3f}")
