"""
Predict the forest cover type from cartographic data: 581,012 places, 7 classes.
The data are downloaded on the first run (11 MB). Training takes about 20 minutes
on two CPU cores, considerably less on a modern PC with a GPU, and needs about
3 GB of memory.
"""

import numpy as np
from nfkn import NFKNClassifier
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split

# 10 numeric inputs, followed by indicator columns for 4 wilderness areas and 40
# soil types, which are turned back into two nominal inputs
data, y = fetch_covtype(return_X_y=True)
X = np.column_stack([data[:, :10], data[:, 10:14].argmax(1), data[:, 14:].argmax(1)])

# Test set with 20% of the data, validation set with 20% of the rest, not used here
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=116203, stratify=y, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=92962, stratify=y_train, random_state=0)

# Three hidden layers with 128 neurons each; more MFs for the numeric inputs
model = NFKNClassifier((128, 128, 128), n_mfs=[15, 5, 5, 5], order=4, init="svd",
                       epochs=50, batch_size=1024, weight_reg=0.01, dropout=0.05,
                       categorical_features=[10, 11], device="auto",
                       dtype="float32", random_state=0, verbose=True)
model.fit(X_train, y_train)

# Print summary
n_weights = sum(p.numel() for p in model.network_.parameters())
print(f"Weights: {n_weights}")
print(f"Test accuracy: {100 * model.score(X_test, y_test):.2f}%")
