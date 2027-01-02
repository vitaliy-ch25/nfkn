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
                       weight_reg=0.1, device="auto",
                       dtype="float32", random_state=0, verbose=True)
model.fit(X_train, y_train)

# Print summary
n_weights = sum(p.numel() for p in model.network_.parameters())
print(f"Weights: {n_weights}")
print(f"Test error: {100 * (1 - model.score(X_test, y_test)):.2f}%")
