"""
nfkn.estimators: Scikit-learn Estimators

Classes:
--------
- NFKNRegressor  : Regression with one or more outputs
- NFKNClassifier : Classification with two or more classes
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .network import NFKN
from .training import train


def _device(name):
    """"auto" stands for the first available of CUDA, Intel XPU and CPU."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"


class _NFKNBase(BaseEstimator):
    def __init__(self, hidden_layer_sizes=(8, 8), n_mfs=5, order=4, *,
                 categorical_features=None, method="adamw", epochs=100, lr=0.1,
                 batch_size=64, dropout=0.0, weight_reg=0.0, relative_ridge=False,
                 pinv=False, center=True, init="auto", autosize=False,
                 input_range="minmax", n_sigmas=None, early_stopping=False,
                 validation_fraction=0.2, patience=None, device="cpu", dtype="float64",
                 random_state=None, verbose=False):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.n_mfs = n_mfs
        self.order = order
        self.categorical_features = categorical_features
        self.method = method
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.dropout = dropout
        self.weight_reg = weight_reg
        self.relative_ridge = relative_ridge
        self.pinv = pinv
        self.center = center
        self.init = init
        self.autosize = autosize
        self.input_range = input_range
        self.n_sigmas = n_sigmas
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.device = device
        self.dtype = dtype
        self.random_state = random_state
        self.verbose = verbose

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _build(self, n_outputs: int, cross_entropy: bool) -> NFKN:
        sizes = [self.n_features_in_, *self.hidden_layer_sizes, n_outputs]
        settings = {}
        for name in ("n_mfs", "order"):
            value = getattr(self, name)
            value = [value] * (len(sizes) - 1) if isinstance(value, int) else list(value)
            if len(value) == len(sizes) - 1 and self.categorical_features is not None:
                first = value[0]
                first = [first] * sizes[0] if isinstance(first, int) else list(first)
                for i in self.categorical_features:
                    first[i] = {"n_mfs": None, "order": 1}[name]
                value[0] = first
            settings[name] = value
        activation = None
        if cross_entropy:
            activation = "logsig" if n_outputs == 1 else "softmax"
        return NFKN(sizes, **settings, output_activation=activation,
                    dtype=getattr(torch, self.dtype), device=_device(self.device))

    def _tensor(self, a):
        return torch.tensor(np.asarray(a), dtype=getattr(torch, self.dtype),
                            device=_device(self.device))

    def _train(self, X, Y, X_val=None, Y_val=None, cross_entropy=False, stratify=None):
        if self.dtype not in ("float64", "float32"):
            raise ValueError(f'dtype must be "float64" or "float32", got {self.dtype!r}.')
        if self.dtype == "float32" and self.method not in ("adamw", "lbfgs", "rprop"):
            raise ValueError(f'method={self.method!r} solves least-squares problems and requires '
                             'dtype="float64".')
        self.network_ = self._build(Y.shape[1], cross_entropy)
        if X_val is None and self.early_stopping:
            X, X_val, Y, Y_val = train_test_split(
                X, Y, test_size=self.validation_fraction, random_state=self.random_state,
                stratify=stratify)
        if X_val is not None:
            X_val, Y_val = self._tensor(X_val), self._tensor(Y_val)
        seed = int(check_random_state(self.random_state).randint(2**31 - 1))
        self.history_ = train(
            self.network_, self._tensor(X), self._tensor(Y), method=self.method,
            epochs=self.epochs, lr=self.lr, batch_size=self.batch_size, dropout=self.dropout,
            weight_reg=self.weight_reg,
            relative_ridge=self.relative_ridge, pinv=self.pinv, center=self.center, init=self.init,
            autosize=self.autosize, input_range=self.input_range, n_sigmas=self.n_sigmas,
            x_val=X_val, y_val=Y_val, patience=self.patience, seed=seed,
            verbose=self.verbose)
        self.hidden_layer_sizes_ = tuple(layer.n_outputs for layer in self.network_.layers[:-1])
        self.n_iter_ = len(self.history_.loss)

    def _check_validation(self, X_val, y_val, **checks):
        if (X_val is None) != (y_val is None):
            raise ValueError("X_val and y_val must be given together.")
        if X_val is None:
            return None, None
        return validate_data(self, X_val, y_val, reset=False, dtype=np.float64,
                             ensure_all_finite="allow-nan", **checks)

    def _outputs(self, X) -> np.ndarray:
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64, ensure_all_finite="allow-nan")
        with torch.no_grad():
            return self.network_.linear_output(self._tensor(X)).cpu().numpy()


class NFKNRegressor(RegressorMixin, _NFKNBase):
    """
    Neuro-fuzzy Kolmogorov's network for regression with one or more outputs.

    See :class:`nfkn.NFKN` for the architecture and :func:`nfkn.train` for the
    training options. Targets are standardized internally.

    Parameters
    ----------
        hidden_layer_sizes : tuple of int
            ``()`` gives a single layer, which ``method="rprop_ls"`` fits in one step.
            With ``init="auto"`` or ``"svd"``, too many neurons for the number of inputs and
            MFs raise an error, unless ``autosize=True`` reduces them.
        n_mfs, order : int, or a sequence with one entry per layer
            Architecture of the layers, as for :class:`nfkn.NFKN`.
        method, epochs, lr, batch_size, dropout, weight_reg
            Training options, as for :func:`nfkn.train`.
        relative_ridge, pinv, center, init, autosize, input_range, n_sigmas
            Further training options, as for :func:`nfkn.train`.
        categorical_features : sequence of int or None
            Columns that get one box MF per distinct value, in numeric coding.
            Unknown categories are treated like missing values.
        early_stopping : bool
            Hold out a random ``validation_fraction`` and keep the state with the
            lowest validation loss. ``patience`` is the number of epochs without
            improvement after which training stops; None runs all epochs, which
            suits the learning rate schedule of ``method="adamw"``. For time
            series, pass a validation block to :meth:`fit` instead.
        validation_fraction : float
            Part of the training data that ``early_stopping`` holds out.
        patience : int or None
            See ``early_stopping``.
        device : str or torch.device
            For example "cpu", "cuda" (NVIDIA) or "xpu" (Intel). "auto"
            takes a GPU if there is one, which pays off for wide networks and large
            mini-batches. Some GPUs require ``dtype="float32"``.
        dtype : "float64" or "float32"
            Precision. "float32" is available for the methods "adamw", "lbfgs" and
            "rprop".
        random_state : int, RandomState instance or None
            For random initial weights, the order of the rows, dropout, and the
            data held out by ``early_stopping``.
        verbose : bool
            Print the device and the progress during training.

    Attributes
    ----------
        network_ : NFKN
            The trained network.
        history_ : History
            Training curves.
        n_iter_ : int
            Number of epochs.
        hidden_layer_sizes_ : tuple of int
            Neurons in the hidden layers, fewer than given if ``autosize`` reduced them.
    """

    def fit(self, X, y, *, X_val=None, y_val=None):
        """
        Train the network.

        With ``X_val`` and ``y_val``, the state with the lowest validation loss is
        kept, and ``early_stopping`` and ``validation_fraction`` are not used.
        """
        X, y = validate_data(self, X, y, dtype=np.float64, ensure_all_finite="allow-nan",
                             multi_output=True, y_numeric=True)
        X_val, y_val = self._check_validation(X_val, y_val, multi_output=True, y_numeric=True)
        y = np.asarray(y, dtype=np.float64)
        self._single_output = y.ndim == 1
        Y = y.reshape(len(y), -1)
        self.y_mean_, scale = Y.mean(0), Y.std(0)
        self.y_scale_ = np.where(scale > 0, scale, 1.0)
        if y_val is not None:
            y_val = np.asarray(y_val, dtype=np.float64)
            if y_val.shape[1:] != y.shape[1:]:
                raise ValueError("y_val must have as many outputs as y.")
            y_val = (y_val.reshape(len(y_val), -1) - self.y_mean_) / self.y_scale_
        self._train(X, (Y - self.y_mean_) / self.y_scale_, X_val, y_val)
        return self

    def predict(self, X):
        """Predicted targets in their original units, shaped like ``y`` in :meth:`fit`."""
        Y = self._outputs(X) * self.y_scale_ + self.y_mean_
        return Y[:, 0] if self._single_output else Y

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        return tags


class NFKNClassifier(ClassifierMixin, _NFKNBase):
    """
    Neuro-fuzzy Kolmogorov's network for classification.

    With ``loss="cross_entropy"`` the outputs are class probabilities: a
    single logsig output for two classes, softmax for three or more. With
    ``loss="sse"`` the class indicators are fitted by linear outputs, one for
    two classes and otherwise one per class, and there is no ``predict_proba``.
    By default, the loss is cross-entropy, or squared error for the methods
    "rprop_ls" and "als", which require linear outputs.

    Parameters
    ----------
        loss : "cross_entropy", "sse" or None
            See above. None chooses the loss that suits the method.

    All other parameters are the same as for :class:`NFKNRegressor`.

    Attributes
    ----------
        classes_ : ndarray
            The class labels in sorted order.
        network_, history_, n_iter_, hidden_layer_sizes_
            As for :class:`NFKNRegressor`.
    """

    def __init__(self, hidden_layer_sizes=(8, 8), n_mfs=5, order=4, *,
                 loss=None, categorical_features=None, method="adamw", epochs=100, lr=0.1,
                 batch_size=64, dropout=0.0, weight_reg=0.0, relative_ridge=False,
                 pinv=False, center=True, init="auto", autosize=False,
                 input_range="minmax", n_sigmas=None, early_stopping=False,
                 validation_fraction=0.2, patience=None, device="cpu", dtype="float64",
                 random_state=None, verbose=False):
        super().__init__(
            hidden_layer_sizes, n_mfs, order,
            categorical_features=categorical_features, method=method, epochs=epochs, lr=lr,
            batch_size=batch_size, dropout=dropout, weight_reg=weight_reg,
            relative_ridge=relative_ridge, pinv=pinv, center=center, init=init,
            autosize=autosize, input_range=input_range, n_sigmas=n_sigmas,
            early_stopping=early_stopping, validation_fraction=validation_fraction,
            patience=patience, device=device, dtype=dtype, random_state=random_state,
            verbose=verbose)
        self.loss = loss

    @property
    def _cross_entropy(self) -> bool:
        if self.loss not in (None, "sse", "cross_entropy"):
            raise ValueError(f"loss must be 'sse', 'cross_entropy' or None, got {self.loss!r}.")
        if self.loss is None:
            return self.method not in ("rprop_ls", "als")
        return self.loss == "cross_entropy"

    def fit(self, X, y, *, X_val=None, y_val=None):
        """
        Train the network.

        With ``X_val`` and ``y_val``, the state with the lowest validation loss is
        kept, and ``early_stopping`` and ``validation_fraction`` are not used.
        """
        X, y = validate_data(self, X, y, dtype=np.float64, ensure_all_finite="allow-nan")
        X_val, y_val = self._check_validation(X_val, y_val)
        check_classification_targets(y)
        self.classes_, codes = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("The data contain only one class.")
        Y = self._indicators(codes)
        if y_val is not None:
            if not np.isin(y_val, self.classes_).all():
                raise ValueError("y_val contains classes that do not occur in y.")
            y_val = self._indicators(np.searchsorted(self.classes_, y_val))
        self._train(X, Y, X_val, y_val, self._cross_entropy,
                    stratify=codes if self.early_stopping else None)
        return self

    def _indicators(self, codes):
        Y = np.eye(len(self.classes_))[codes]
        return Y[:, 1:] if len(self.classes_) == 2 else Y

    def decision_function(self, X):
        """Class scores; for two classes a single score, positive for the second."""
        out = self._outputs(X)
        if out.shape[1] > 1:
            return out
        return out[:, 0] - (0.0 if self._cross_entropy else 0.5)

    def predict(self, X):
        """Class labels with the highest score."""
        d = self.decision_function(X)
        return self.classes_[(d > 0).astype(int) if d.ndim == 1 else d.argmax(1)]

    def _has_proba(self):
        if not self._cross_entropy:
            raise AttributeError("predict_proba requires the cross-entropy loss.")
        return True

    @available_if(_has_proba)
    def predict_proba(self, X):
        """Class probabilities, one column per class. Requires the cross-entropy loss."""
        out = torch.as_tensor(self._outputs(X))
        if out.shape[1] > 1:
            return torch.softmax(out, 1).numpy()
        return torch.sigmoid(torch.cat([-out, out], 1)).numpy()
