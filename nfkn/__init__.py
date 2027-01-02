"""
nfkn: Neuro-Fuzzy Kolmogorov's Networks in PyTorch

Modules:
--------
- estimators     : Scikit-learn estimators NFKNRegressor and NFKNClassifier
- network        : NFKN and its layers, NFNLayer
- training       : Training methods
- initialization : Initialization of the hidden layers
- solvers        : Regularized least squares
- basis          : B-spline membership functions
"""

from .estimators import NFKNClassifier, NFKNRegressor
from .network import NFKN, NFNLayer
from .training import History, train

__version__ = "0.2.0"
__all__ = ["NFKN", "NFNLayer", "NFKNClassifier", "NFKNRegressor", "History", "train"]
