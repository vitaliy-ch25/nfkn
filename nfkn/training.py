"""
nfkn.training: Training Methods

This module trains an NFKN in place. The loss follows from the network: the
sum of squared errors for linear outputs, cross-entropy for a logsig or
softmax output.

Main Function:
--------------
- train   : Train a network with one of the methods below
- History : Training curves returned by train

Training Methods:
-----------------
- adamw    : Mini-batch training of all layers with AdamW. The hidden outputs
             are batch normalized, and the MFs of the following layer span two
             standard deviations on either side of the mean. The learning rate
             follows a one-cycle schedule.
- rprop    : Full-batch training of all layers with PyTorch's Rprop and "grid
             inflation": in every epoch the MFs of each layer after the first
             are moved to the current [min, max] of the preceding outputs.
- rprop_ls : The same for the hidden layers, while the output layer is fitted
             by least squares in every epoch. For linear outputs.
- als      : Alternating least squares for two-layer networks with linear
             outputs, whose output layer has triangular MFs and constant
             consequents. The hidden outputs are rescaled to [0, 1] in every
             epoch.

Notes:
------
- With "als", the synapses of the output layer are piecewise linear, so the
  network is linear in the hidden weights as long as no hidden output changes
  its interval

References:
-----------
- rprop : Kolodyazhniy (2011), FCTA 2011
- als   : Kolodyazhniy & Bodyanskiy (2004), KES 2004
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Real

import torch
from torch import Tensor

from .initialization import initialize
from .network import NFKN
from .solvers import fit_linear_layer, solve_gram, solve_pinv

METHODS = ("adamw", "rprop", "rprop_ls", "als")
N_SIGMA = 2.0  # half-width of the MF range in standard deviations for "adamw"


@dataclass
class History:
    """
    Training curves: RMSE for linear outputs, otherwise cross-entropy per row.

    For "adamw", ``loss`` is the average over the mini-batches of an epoch.
    The network is left in the state of ``best_epoch`` (counted from 0).
    """

    loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0


def _loss(net: NFKN, out: Tensor, y: Tensor) -> Tensor:
    """Total loss of the linear outputs; cross-entropy includes the activation."""
    if net.output_activation is None:
        return ((out - y) ** 2).sum()
    if net.output_activation == "logsig":
        return torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction="sum")
    return torch.nn.functional.cross_entropy(out, y, reduction="sum")


def _report(net: NFKN, total: float, y: Tensor) -> float:
    return math.sqrt(total / y.numel()) if net.output_activation is None else total / len(y)


def _snapshot(net: NFKN):
    return [(layer.weight.detach().clone(), list(layer.centers)) for layer in net.layers]


@torch.no_grad()
def _restore(net: NFKN, state) -> None:
    for layer, (w, centers) in zip(net.layers, state):
        layer.weight.copy_(w)
        layer.centers = list(centers)
        layer._regroup()


def _als_hidden_step(net: NFKN, b1: Tensor, y: Tensor, reg: float, relative: bool,
                     pinv: bool, chunk: int = 4096) -> None:
    """Least-squares fit of the hidden weights of the linearized network."""
    hidden, output = net.layers
    n, m, q = hidden.n_outputs, hidden.n_weights, output.n_outputs
    gram = b1.new_zeros(n * m, n * m)
    rhs = b1.new_zeros(n * m)
    matrix, target_all = [], []  # for the pseudoinverse only
    for start in range(0, len(b1), chunk):
        b, target = b1[start : start + chunk], y[start : start + chunk]
        h = (b @ hidden.weight.T).detach().requires_grad_(True)
        out = output(h)
        for j in range(q):
            slope, = torch.autograd.grad(out[:, j].sum(), h, retain_graph=j < q - 1)
            rest = target[:, j] - (out[:, j].detach() - (slope * h.detach()).sum(1))
            phi = (slope[:, :, None] * b[:, None, :]).flatten(1)
            if pinv:
                matrix.append(phi)
                target_all.append(rest)
            else:
                gram += phi.T @ phi
                rhs += phi.T @ rest
    with torch.no_grad():
        if pinv:
            w = solve_pinv(torch.cat(matrix), torch.cat(target_all))
        else:
            w = solve_gram(gram, rhs[:, None], reg, relative)
        hidden.weight.copy_(w.reshape(n, m))


def train(
    net: NFKN,
    x: Tensor,
    y: Tensor,
    *,
    method: str = "adamw",
    epochs: int = 100,
    lr: float = 0.1,
    batch_size: int = 64,
    dropout: float = 0.0,
    weight_reg: float | Sequence[float] = 0.0,
    relative_ridge: bool = False,
    pinv: bool = False,
    center: bool = True,
    init: str | Sequence[str] | None = "svd",
    x_val: Tensor | None = None,
    y_val: Tensor | None = None,
    patience: int | None = None,
    seed: int = 0,
) -> History:
    """
    Train a network in place and return the training curves.

    Parameters
    ----------
        net : NFKN
        x, y : (N, d) and (N, Q) tensors
            ``x`` may contain NaN. For a network with a logsig or softmax output,
            ``y`` holds class probabilities: a 0/1 column for logsig, one-hot rows
            for softmax. With linear outputs and "adamw" or "rprop", ``y`` should
            be standardized, because the step sizes do not adapt to its scale.
        method : "adamw", "rprop", "rprop_ls" or "als"
            "rprop_ls" and "als" require linear outputs. "als" also requires two
            layers, with MF order 2 and synapse order 0 in the output layer.
        epochs : int
            Number of passes over the training data.
        lr : float
            Largest learning rate of the schedule for "adamw", for
            "rprop" and "rprop_ls" the initial and largest step. Default 0.1.
        batch_size : int
            For "adamw" only; the other methods use all rows in every epoch.
        dropout : float
            For "adamw" only: probability of dropping a hidden neuron. All synapses
            of a dropped neuron give zero output, as for a missing value.
        weight_reg : float or sequence of floats
            Regularization of the weights, one value for all layers or one per
            layer. For "adamw" it is the weight decay. In a layer fitted by least
            squares it is the ridge parameter theta, added to the diagonal of
            the matrix: both layers with "als", the output layer with "rprop_ls".
            Layers trained by Rprop are not regularized; a single value is
            ignored for the hidden layers of "rprop_ls" and refused by "rprop".
        relative_ridge : bool
            Use theta times the largest eigenvalue of the matrix instead of theta.
            For "als" and "rprop_ls" only.
        pinv : bool
            Solve the least-squares problems by the pseudoinverse of the full
            matrix (numpy.linalg.pinv) instead of a ridge. For "als" and
            "rprop_ls" only, with ``weight_reg = 0``. Slower, and "als" keeps a
            matrix with one row per sample and output in memory.
        center : bool
            Center the least-squares problem of the output layer.
        init : "svd", "linear", "orthogonal", a sequence of these, or None
            Hidden weights: singular vectors of the MF matrix (deterministic),
            weights rising from 0 to 1 over the MFs of each input (deterministic,
            for layers with a single neuron), or random orthonormal vectors.
            One value for all hidden layers or one per hidden layer. None keeps
            the present weights.
        x_val, y_val : tensors
            If given, the state with the lowest validation loss is kept. Without
            them, it is the final state for "adamw", whose learning rate decays
            to zero, and the one with the lowest training loss otherwise.
        patience : int or None
            Stop after this many epochs without improvement.
        seed : int
            For the orthogonal initialization, and the mini-batches and dropout
            of "adamw".

    Returns
    -------
        history : History
            Training curves and the epoch whose state was kept
    """
    n_layers = len(net.layers)
    linear = net.output_activation is None
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}.")
    if method in ("rprop_ls", "als") and not linear:
        raise ValueError(f"{method!r} requires linear outputs (output_activation=None).")
    if method == "als":
        last = net.layers[-1]
        if n_layers != 2 or set(last.order) != {2} or set(last.synapse_order) != {0}:
            raise ValueError("'als' requires two layers, with MF order 2 and synapse order 0 "
                             "in the output layer.")
    if not 0 <= dropout < 1:
        raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
    if dropout > 0 and method != "adamw":
        raise ValueError("Dropout is only available for method='adamw'.")
    if (x_val is None) != (y_val is None):
        raise ValueError("x_val and y_val must be given together.")
    if isinstance(weight_reg, Real):
        regs = [weight_reg] * n_layers
        if method == "rprop_ls":
            regs[:-1] = [0.0] * (n_layers - 1)
    else:
        regs = list(weight_reg)
    if len(regs) != n_layers or min(regs) < 0:
        raise ValueError(f"weight_reg must be one value or {n_layers} values, not negative.")
    if any(regs if method == "rprop" else regs[:-1] if method == "rprop_ls" else ()):
        raise ValueError("Layers trained by Rprop cannot be regularized; "
                         "set their weight_reg to 0.")
    if relative_ridge and method not in ("als", "rprop_ls"):
        raise ValueError("relative_ridge requires method 'als' or 'rprop_ls'.")
    if pinv and (method not in ("als", "rprop_ls") or any(regs) or relative_ridge):
        raise ValueError("pinv requires method 'als' or 'rprop_ls' without a ridge.")

    net.layers[0].set_ranges(x)
    if init is not None:
        initialize(net, x, init, seed)
        torch.nn.init.zeros_(net.layers[-1].weight)

    keep = _Keeper(net, patience, x_val, y_val)
    if method == "adamw":
        _train_adamw(net, x, y, keep, epochs, lr, batch_size, dropout, regs, seed)
    else:
        _train_full_batch(net, x, y, keep, method, epochs, lr, regs, relative_ridge,
                          center, pinv)
    return keep.finish()


class _Keeper:
    """Records the losses, keeps the best state and decides when to stop."""

    def __init__(self, net, patience, x_val, y_val):
        self.net, self.patience, self.x_val, self.y_val = net, patience, x_val, y_val
        self.history, self.best, self.best_loss = History(), None, math.inf

    @torch.no_grad()
    def update(self, loss: float, keep_last: bool = False) -> bool:
        """Returns True if training should stop."""
        h, net = self.history, self.net
        h.loss.append(loss)
        if self.x_val is not None:
            total = float(_loss(net, net.linear_output(self.x_val), self.y_val))
            h.val_loss.append(_report(net, total, self.y_val))
            loss, keep_last = h.val_loss[-1], False
        epoch = len(h.loss) - 1
        if loss < self.best_loss or (keep_last and math.isfinite(loss)):
            self.best, self.best_loss, h.best_epoch = _snapshot(net), loss, epoch
        return self.patience is not None and epoch - h.best_epoch >= self.patience

    def finish(self) -> History:
        if self.best is None:
            raise FloatingPointError("Training diverged: the loss was never finite.")
        _restore(self.net, self.best)
        return self.history


def _train_adamw(net, x, y, keep, epochs, lr, batch_size, dropout, regs, seed) -> None:
    layers = net.layers
    if len(layers) > 1 and len(x) < 2:
        raise ValueError(f"Batch normalization needs more than one row, got n_samples = {len(x)}.")
    kw = {"dtype": x.dtype, "device": x.device}
    norms = [torch.nn.BatchNorm1d(layer.n_outputs, affine=False, **kw) for layer in layers[:-1]]
    unit = torch.tensor([[-N_SIGMA], [N_SIGMA]], **kw)
    # Column of the design matrix -> input, to drop all functions of an input
    owner = [torch.repeat_interleave(torch.tensor(layer.weights_per_input)).to(x.device)
             for layer in layers]
    generator = torch.Generator(x.device).manual_seed(seed)

    def normalized_ranges():
        for layer in layers[1:]:
            layer.set_ranges(unit.expand(2, layer.n_inputs))

    @torch.no_grad()
    def actual_ranges():
        # MFs on mean +- 2 sigma without normalization: the same function
        for norm, layer in zip(norms, layers[1:]):
            sigma = torch.sqrt(norm.running_var + norm.eps)
            layer.set_ranges(norm.running_mean + unit * sigma)

    with torch.no_grad():
        first = layers[0].design(x)
    batch_size = min(batch_size, len(x))
    # A last batch with a single row cannot be normalized
    n_batches = len(x) // batch_size + (len(x) % batch_size > 1 or batch_size == 1)
    optimizer = torch.optim.AdamW(
        [{"params": [layer.weight], "weight_decay": reg} for layer, reg in zip(layers, regs)],
        lr=lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=max(epochs * n_batches, 20), pct_start=0.1)
    for _ in range(epochs):
        normalized_ranges()
        total, rows = 0.0, 0
        if n_batches == 1 and batch_size == len(x):  # nothing to shuffle
            batches = [slice(None)]
        else:
            batches = torch.randperm(len(x), generator=generator, device=x.device).split(
                batch_size)[:n_batches]
        for index in batches:
            b, target = first[index], y[index]
            for i, norm in enumerate(norms):
                b = layers[i + 1].design(norm(b @ layers[i].weight.T))
                if dropout > 0:
                    kept = torch.rand(len(b), layers[i + 1].n_inputs, generator=generator,
                                      **kw) >= dropout
                    b = b * kept[:, owner[i + 1]] / (1 - dropout)
            loss = _loss(net, b @ layers[-1].weight.T, target)
            optimizer.zero_grad()
            (loss / target.numel() if net.output_activation is None else loss / len(b)).backward()
            optimizer.step()
            schedule.step()
            total, rows = total + float(loss.detach()), rows + len(b)
        actual_ranges()
        if keep.update(_report(net, total, y[:rows]), keep_last=True):
            break
    for layer in layers:
        layer.weight.grad = None


def _train_full_batch(net, x, y, keep, method, epochs, lr, regs, relative, center,
                      pinv) -> None:
    layers = net.layers
    with torch.no_grad():
        first = layers[0].design(x)
    trained = list(layers) if method == "rprop" else list(layers[:-1])
    if method != "als" and trained:
        optimizer = torch.optim.Rprop([layer.weight for layer in trained], lr=lr,
                                      etas=(0.5, 1.2), step_sizes=(1e-6, lr))
    if method == "rprop_ls" and len(layers) == 1:
        epochs = 1  # the least-squares solution is final
    for epoch in range(epochs):
        with torch.set_grad_enabled(method != "als"):
            b = _align(net, first, rescale=method == "als")
        if method != "rprop":
            fit_linear_layer(layers[-1], b.detach(), y, regs[-1], relative=relative,
                             center=center, pinv=pinv)
        out = b @ layers[-1].weight.T
        loss = _loss(net, out, y)
        if keep.update(_report(net, float(loss.detach()), y)) or epoch == epochs - 1:
            break
        if method == "als":
            _als_hidden_step(net, first, y, regs[0], relative, pinv)
            continue
        weights = [layer.weight for layer in trained]
        for weight, grad in zip(weights, torch.autograd.grad(loss, weights)):
            weight.grad = grad
        optimizer.step()
    for layer in layers:
        layer.weight.grad = None


def _align(net: NFKN, first: Tensor, rescale: bool) -> Tensor:
    """
    Forward pass up to the last layer that also moves the MFs along.

    The MFs of all layers after the first are matched to the preceding
    outputs. ``first`` is the design matrix of the first layer, which never
    changes. Returns the design matrix of the last layer, differentiable with
    respect to the hidden weights.
    """
    b = first
    for this, following in zip(net.layers[:-1], net.layers[1:]):
        if rescale:
            with torch.no_grad():
                out = b @ this.weight.T
                lo, hi = out.amin(0), out.amax(0)
                this.add_offset(-lo)
                this.weight /= torch.where(hi > lo, hi - lo, 1.0)[:, None]
        out = b @ this.weight.T
        # After rescaling, the range is [0, 1] up to rounding. Using the actual
        # ends keeps the extreme points exactly on the outer knots.
        following.set_ranges(out)
        b = following.design(out)
    return b
