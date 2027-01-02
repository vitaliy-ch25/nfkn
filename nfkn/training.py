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
             are batch normalized, and the MFs of the following layer are placed
             by their mean and standard deviation. The learning rate follows a
             one-cycle schedule.
- lbfgs    : Full-batch training of all layers with PyTorch's L-BFGS and a line
             search. The hidden outputs are normalized over all rows, so that
             the MFs stay in place and the loss keeps its form.
- rprop    : Full-batch training of all layers with PyTorch's Rprop and "grid
             inflation": in every epoch the MFs of each layer after the first
             are moved to the current [min, max] of the preceding outputs.
- rprop_ls : The same for the hidden layers, while the output layer is fitted
             by least squares in every epoch. For linear outputs.
- als      : Alternating least squares for two-layer networks with linear
             outputs, whose output layer has triangular MFs. The hidden
             outputs are rescaled to [0, 1] in every epoch.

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
import sys
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Real

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from .initialization import initialize
from .network import BLOCK_ROWS, STORED_BYTES, NFKN, NFNLayer
from .solvers import fit_linear_layer, solve_gram, solve_pinv

METHODS = ("adamw", "lbfgs", "rprop", "rprop_ls", "als")
EPS = 1e-5  # added to the variance of a hidden output, as in BatchNorm1d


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


def _half_widths(layer: NFNLayer, n_sigmas: float | None = None) -> Tensor:
    """
    Half-width of the MF range of each input in standard deviations.

    The marginal MFs of orders 3 and 4 are centered at 3 standard deviations from
    the mean, and the outermost triangular MFs at 2.5, or all at ``n_sigmas``.
    """
    widths = []
    for m, order in zip(layer.n_mfs, layer.order):
        outermost = n_sigmas or {1: 2.0, 2: 2.5}.get(order, 3.0)
        inside = 1.0 if m is None or order < 3 else (m - 1) / (m + 1)
        widths.append(outermost * inside)
    return layer.weight.new_tensor(widths)


def _place(layer: NFNLayer, mean: Tensor | float = 0.0, sigma: Tensor | float = 1.0,
           n_sigmas: float | None = None) -> None:
    """Place the MFs of a layer by the mean and standard deviation of its inputs."""
    half = _half_widths(layer, n_sigmas) * sigma
    layer.set_ranges(torch.stack([mean - half, mean + half]))


def _limit(layer: NFNLayer, x: Tensor, n_sigmas: float | None) -> Tensor:
    """Limit numeric inputs to the MF range given by their mean and standard deviation."""
    if any(m is not None and q == 1 for m, q in zip(layer.n_mfs, layer.order)):
        raise ValueError("input_range='sigma' requires numeric inputs with MF order 2 or higher.")
    mean = x.nanmean(0)
    half = _half_widths(layer, n_sigmas) * (x - mean).square().nanmean(0).sqrt()
    numeric = torch.tensor([m is not None for m in layer.n_mfs], device=x.device)
    return torch.where(numeric, torch.minimum(torch.maximum(x, mean - half), mean + half), x)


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


def _select(x: Tensor, rows: slice | Tensor) -> Tensor:
    """x[rows], without tensor indices, which are reported to fail on some Intel GPUs."""
    return x[rows] if isinstance(rows, slice) else x.index_select(0, rows)


class _InputMFs:
    """
    Design matrix of the first layer, which does not change during training.

    ``mfs[rows]`` gives the matrix for the selected rows. It is computed only
    once. With many rows, only the active MFs are stored, and if they need more
    than STORED_BYTES, they are computed again whenever they are needed.
    """

    @torch.no_grad()
    def __init__(self, layer: NFNLayer, x: Tensor):
        self.matrix, self.n_columns = None, layer.n_weights
        if len(x) <= BLOCK_ROWS:
            self.matrix = layer.design(x)
            return
        shape = len(x), layer.active(x[:1])[0].shape[1]
        self.layer, self.x = layer, x
        self.index = None
        if shape[0] * shape[1] * (4 + x.element_size()) > STORED_BYTES:
            return
        self.index = x.new_empty(shape, dtype=torch.int32)
        self.values = x.new_empty(shape)
        for start in range(0, len(x), BLOCK_ROWS):
            rows = slice(start, start + BLOCK_ROWS)
            self.index[rows], self.values[rows] = layer.active(x[rows])

    def __getitem__(self, rows) -> Tensor:
        if self.matrix is not None:
            return _select(self.matrix, rows)
        if self.index is None:
            with torch.no_grad():
                return self.layer.design(_select(self.x, rows))
        values = _select(self.values, rows)
        return values.new_zeros(len(values), self.n_columns).scatter_add_(
            1, _select(self.index, rows).long(), values)


def _outputs(layer: NFNLayer, x: Tensor, mfs: _InputMFs | None = None) -> Tensor:
    """
    Outputs of a layer for all rows, with gradients.

    ``mfs`` is given for the first layer. With many rows, the MFs are computed
    block by block, and once more for the gradients, instead of being kept.
    """
    def product(rows):
        return (layer.design(x[rows]) if mfs is None else mfs[rows]) @ layer.weight.T

    if len(x) <= BLOCK_ROWS:
        return product(slice(None))
    return torch.cat([
        checkpoint(product, slice(i, i + BLOCK_ROWS), use_reentrant=False,
                   preserve_rng_state=False) for i in range(0, len(x), BLOCK_ROWS)])


def _als_hidden_step(net: NFKN, b1: _InputMFs, y: Tensor, reg: float, relative: bool,
                     pinv: bool, chunk: int = 4096) -> None:
    """Least-squares fit of the hidden weights of the linearized network."""
    hidden, output = net.layers
    n, m, q = hidden.n_outputs, hidden.n_weights, output.n_outputs
    gram = y.new_zeros(n * m, n * m)
    rhs = y.new_zeros(n * m)
    matrix, target_all = [], []  # for the pseudoinverse only
    for start in range(0, len(y), chunk):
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
    init: str | Sequence[str] | None = "auto",
    autosize: bool = False,
    input_range: str = "minmax",
    n_sigmas: float | Sequence[float] | None = None,
    x_val: Tensor | None = None,
    y_val: Tensor | None = None,
    patience: int | None = None,
    seed: int = 0,
    verbose: bool = False,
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
        method : "adamw", "lbfgs", "rprop", "rprop_ls" or "als"
            "rprop_ls" and "als" require linear outputs. "als" also requires two
            layers, with MF order 2 in the output layer.
        epochs : int
            Number of passes over the training data, for "lbfgs" the number of
            iterations. Training with "lbfgs" ends earlier if it makes no progress.
        lr : float
            Largest learning rate of the schedule for "adamw", for
            "rprop" and "rprop_ls" the initial and largest step. Default 0.1.
            Not used by "lbfgs", which finds its step by a line search.
        batch_size : int
            For "adamw" only; the other methods use all rows in every epoch.
        dropout : float
            For "adamw" only: probability of dropping a hidden neuron. All synapses
            of a dropped neuron give their mean output over the mini-batch.
        weight_reg : float or sequence of floats
            Regularization of the weights, one value for all layers or one per
            layer. For "adamw" it is the weight decay. In a layer fitted by least
            squares it is the ridge parameter theta, added to the diagonal of
            the matrix: both layers with "als", the output layer with "rprop_ls".
            For "lbfgs" it is the same ridge for every layer: theta times the sum of
            the squared weights is added to the total loss over all rows.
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
        init : "auto", "svd", "linear", "orthogonal", a sequence of these, or None
            Hidden weights: singular vectors of the MF matrix (deterministic),
            straight lines (deterministic for a single neuron, otherwise with
            random orthogonal slopes), or random orthonormal vectors. "auto" is
            "linear" for layers with a single neuron and "svd" for all others.
            One value for all hidden layers or one per hidden layer. None keeps
            the present weights.
        autosize : bool
            The singular vectors provide only as many neurons as the MF matrix has
            independent columns. False raises an error if a layer has more. True
            takes the given sizes as upper limits: it reduces such layers of ``net``,
            one after the other, to the largest possible number of neurons. Layers
            with "linear" or "orthogonal" keep their size.
        input_range : "minmax" or "sigma"
            MF range of the numeric inputs. "minmax" is the range of the training
            data. "sigma" is less sensitive to outliers: it places the marginal
            MFs of orders 3 and 4 at the mean +- 3 standard deviations and the
            outermost triangular MFs at +- 2.5, but never extends beyond the data.
            It requires MF order 2 or higher and has no effect on categorical inputs.
            Centers from :meth:`nfkn.NFNLayer.set_centers` stay where they are.
        n_sigmas : None, float or sequence with one entry per layer
            Distance of the marginal (orders 3 and 4) or outermost (order 2) MFs from
            the mean in standard deviations, instead of the 3 and 2.5 above. Applies
            wherever this rule places the MFs: to the inputs with
            ``input_range="sigma"``, and to the following layers with "adamw" and
            "lbfgs". Rarely needed.
        x_val, y_val : tensors
            If given, the state with the lowest validation loss is kept. Without
            them, it is the final state for "adamw" and "lbfgs", and the one with
            the lowest training loss otherwise.
        patience : int or None
            Stop after this many epochs without improvement.
        seed : int
            For the orthogonal and linear initialization, and the mini-batches and
            dropout of "adamw".
        verbose : bool
            Print the device and the progress to the standard error stream.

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
        if n_layers != 2 or set(last.order) != {2}:
            raise ValueError("'als' requires two layers, with MF order 2 in the output layer.")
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

    if input_range not in ("minmax", "sigma"):
        raise ValueError(f"input_range must be 'minmax' or 'sigma', got {input_range!r}.")
    each = isinstance(n_sigmas, Sequence)
    sigmas = list(n_sigmas) if each else [n_sigmas] * n_layers
    if len(sigmas) != n_layers or any(s is not None and not 0 < s < math.inf for s in sigmas):
        raise ValueError(f"n_sigmas must be one positive number or {n_layers}, one per layer.")
    used = [input_range == "sigma"] + [method in ("adamw", "lbfgs")] * (n_layers - 1)
    if n_sigmas is not None and (not any(used) or each and any(
            s is not None and not u for s, u in zip(sigmas, used))):
        raise ValueError("n_sigmas applies to the inputs with input_range='sigma' and to the "
                         "following layers with method 'adamw' or 'lbfgs' only.")
    if autosize and init is None:
        raise ValueError("autosize=True requires init='auto' or 'svd'.")
    progress = _Progress(x, epochs) if verbose else None
    net.layers[0].set_ranges(
        _limit(net.layers[0], x, sigmas[0]) if input_range == "sigma" else x, keep_free=True)
    net.layers[0].unknown.zero_()
    if init is not None:
        before = [layer.n_outputs for layer in net.layers[:-1]]
        initialize(net, x, init, seed, autosize)
        sizes = [layer.n_outputs for layer in net.layers[:-1]]
        if progress and sizes != before:
            print(f"Hidden layers reduced from {before} to {sizes} neurons", file=sys.stderr,
                  flush=True)
        torch.nn.init.zeros_(net.layers[-1].weight)

    keep = _Keeper(net, x, patience, x_val, y_val, progress)
    if method == "adamw":
        _train_adamw(net, x, y, keep, epochs, lr, batch_size, dropout, regs, seed, sigmas)
    elif method == "lbfgs":
        _train_lbfgs(net, x, y, keep, epochs, regs, sigmas)
    else:
        _train_full_batch(net, x, y, keep, method, epochs, lr, regs, relative_ridge,
                          center, pinv)
    return keep.finish()


class _Progress:
    """Prints the device, the losses, the time used and an estimate of the time left."""

    def __init__(self, x: Tensor, epochs: int):
        kind, name = x.device.type, x.device.type
        if kind in ("cuda", "xpu"):
            name += f" ({getattr(torch, kind).get_device_name(x.device)})"
        self.epochs, self.start, self.shown, self.width = epochs, time.perf_counter(), 0.0, 0
        self.losses, self.terminal, self.prepared = "", sys.stderr.isatty(), 0.0
        print(f"Training on {name}, {x.dtype.itemsize * 8} bits, {len(x):,} rows",
              file=sys.stderr, flush=True)

    def show(self, done: float, last: bool = False) -> None:
        """``done`` is the number of finished epochs, with a fraction within an epoch."""
        used = time.perf_counter() - self.start
        # In a terminal, one line that is renewed twice per second, otherwise a line per 10 %
        due = used - self.shown >= 0.5 if self.terminal else done >= self.shown + self.epochs / 10
        if not (due or last) or (last and not self.terminal and self.shown == done):
            return
        self.shown = used if self.terminal else done
        text = f"Epoch {math.ceil(done)}/{self.epochs}{self.losses}, {_duration(used)}"
        if not last:
            pace = (used - self.prepared) / done  # without the initialization
            text += f", about {_duration(pace * (self.epochs - done))} left"
        self.width = max(self.width, len(text))
        text = "\r" + text.ljust(self.width) if self.terminal else text
        print(text, end="\n" if last or not self.terminal else "", file=sys.stderr, flush=True)


def _duration(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    if minutes >= 60:
        return f"{minutes // 60}:{minutes % 60:02d}:{seconds:02d} h"
    return f"{minutes}:{seconds:02d} min" if minutes else f"{seconds} s"


class _Keeper:
    """Records the losses, keeps the best state and decides when to stop."""

    def __init__(self, net, x, patience, x_val, y_val, progress=None):
        self.net, self.patience, self.x_val, self.y_val = net, patience, x_val, y_val
        self.history, self.best, self.best_loss = History(), None, math.inf
        self.progress = progress
        if progress:
            progress.prepared = time.perf_counter() - progress.start
        # Mean MF values of the inputs that are always known in the training data
        layer = net.layers[0]
        with torch.no_grad():
            mean = sum(layer.design(block).sum(0) for block in x.split(BLOCK_ROWS)) / len(x)
            known = ~layer.is_unknown(x).any(0)
            self.mean = mean * known.index_select(0, layer.owner)

    def set_unknown_rules(self) -> None:
        """
        Consequents of the rules for unknown inputs.

        If an input is missing in some training rows, the network has learned
        with an output of zero in these rows, and this stays so. Otherwise a
        missing value gets the mean output of the synapse.
        """
        layer = self.net.layers[0]
        layer.unknown.copy_(layer.synapse_means(self.mean))

    @torch.no_grad()
    def update(self, loss: float, keep_last: bool = False) -> bool:
        """Returns True if training should stop."""
        h, net = self.history, self.net
        # NaN in a hidden layer would count as a missing value and give a finite loss
        broken = not all(torch.isfinite(layer.weight).all() for layer in net.layers)
        loss = math.nan if broken else loss
        h.loss.append(loss)
        if self.x_val is not None and not broken:
            self.set_unknown_rules()
            total = float(_loss(net, net.linear_output(self.x_val), self.y_val))
            h.val_loss.append(_report(net, total, self.y_val))
            loss, keep_last = h.val_loss[-1], False
        elif self.x_val is not None:
            h.val_loss.append(math.nan)
        epoch = len(h.loss) - 1
        if loss < self.best_loss or (keep_last and math.isfinite(loss)):
            self.best, self.best_loss, h.best_epoch = _snapshot(net), loss, epoch
        if self.progress:
            self.progress.losses = f", loss {h.loss[-1]:.4g}" + (
                f", validation loss {h.val_loss[-1]:.4g}" if h.val_loss else "")
            self.progress.show(epoch + 1)
        return broken or self.patience is not None and epoch - h.best_epoch >= self.patience

    def finish(self) -> History:
        if self.progress:
            self.progress.show(len(self.history.loss), last=True)
        if self.best is None:
            raise FloatingPointError("Training diverged: the loss was never finite.")
        if not math.isfinite(self.history.loss[-1]):
            warnings.warn(
                f"Training diverged in epoch {len(self.history.loss)}: the loss is not finite. The "
                f"network is that of epoch {self.history.best_epoch + 1}. Try a smaller lr or "
                "another device.", RuntimeWarning, stacklevel=3)
        _restore(self.net, self.best)
        self.set_unknown_rules()
        return self.history


def _foreach(x: Tensor) -> bool | None:
    """Update one weight matrix at a time on Intel GPUs, otherwise the default of PyTorch."""
    # The joint update of all matrices ("foreach") sometimes gives wrong weights on an
    # Arc 140V with PyTorch 2.16, about once in 10,000 steps
    return False if x.device.type == "xpu" else None


def _train_adamw(net, x, y, keep, epochs, lr, batch_size, dropout, regs, seed, sigmas) -> None:
    layers = net.layers
    if len(layers) > 1 and len(x) < 2:
        raise ValueError(f"Batch normalization needs more than one row, got n_samples = {len(x)}.")
    kw = {"dtype": x.dtype, "device": x.device}
    norms = [torch.nn.BatchNorm1d(layer.n_outputs, affine=False, **kw) for layer in layers[:-1]]
    # Column of the design matrix -> input, to drop all functions of an input
    owner = [layer.owner for layer in layers]
    generator = torch.Generator(x.device).manual_seed(seed)
    # The rows are shuffled on the CPU: the same order on every device, and sorting and
    # running sums are reported to be unreliable on some integrated Intel GPUs
    shuffler = generator if x.device.type == "cpu" else torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def actual_ranges():
        # The same MFs in the units of the hidden outputs, without normalization
        if n_batches == 1 and batch_size == len(x):
            _place_exactly(net, x, first, sigmas)
            return
        for norm, layer, number in zip(norms, layers[1:], sigmas[1:]):
            _place(layer, norm.running_mean, torch.sqrt(norm.running_var + norm.eps), number)

    first = _InputMFs(layers[0], x)
    batch_size = min(batch_size, len(x))
    # A last batch with a single row cannot be normalized
    n_batches = len(x) // batch_size + (len(x) % batch_size > 1 or batch_size == 1)
    optimizer = torch.optim.AdamW(
        [{"params": [layer.weight], "weight_decay": reg} for layer, reg in zip(layers, regs)],
        lr=lr, foreach=_foreach(x))
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=max(epochs * n_batches, 20), pct_start=0.1)
    for epoch in range(epochs):
        for layer, number in zip(layers[1:], sigmas[1:]):
            _place(layer, n_sigmas=number)
        total, rows = 0.0, 0
        if n_batches == 1 and batch_size == len(x):  # nothing to shuffle
            batches = [slice(None)]
        else:
            batches = torch.randperm(len(x), generator=shuffler).to(x.device).split(
                batch_size)[:n_batches]
        for index in batches:
            b, target = first[index], _select(y, index)
            for i, norm in enumerate(norms):
                b = layers[i + 1].design(norm(b @ layers[i].weight.T))
                if dropout > 0:
                    kept = torch.rand(len(b), layers[i + 1].n_inputs, generator=generator,
                                      **kw) >= dropout
                    mean = b.mean(0)
                    kept = kept.to(b).index_select(1, owner[i + 1])
                    b = mean + (b - mean) * kept / (1 - dropout)
            loss = _loss(net, b @ layers[-1].weight.T, target)
            optimizer.zero_grad()
            (loss / target.numel() if net.output_activation is None else loss / len(b)).backward()
            optimizer.step()
            schedule.step()
            total, rows = total + loss.detach(), rows + len(b)
            if keep.progress and rows < len(x):
                keep.progress.show(epoch + rows / len(x))
        actual_ranges()
        if keep.update(_report(net, float(total), y[:rows]), keep_last=True):
            break
    for layer in layers:
        layer.weight.grad = None


@torch.no_grad()
def _place_exactly(net: NFKN, x: Tensor, first: _InputMFs, sigmas: list) -> None:
    """Place the hidden MFs by the mean and variance of all rows."""
    for this, following, number in zip(net.layers[:-1], net.layers[1:], sigmas[1:]):
        x, first = _outputs(this, x, first), None
        _place(following, x.mean(0), torch.sqrt(x.var(0, unbiased=False) + EPS), number)


def _train_lbfgs(net, x, y, keep, epochs, regs, sigmas) -> None:
    layers, weights = net.layers, [layer.weight for layer in net.layers]
    scale = y.numel() if net.output_activation is None else len(y)
    first = _InputMFs(layers[0], x)
    last = {}  # the most recent evaluation: weights, objective, gradients, loss, statistics

    def evaluate():
        if last and all(torch.equal(w, old) for w, old in zip(weights, last["weights"])):
            return
        h, mfs, statistics = x, first, []
        for this in layers[:-1]:
            out = _outputs(this, h, mfs)
            mean, sigma = out.mean(0), torch.sqrt(out.var(0, unbiased=False) + EPS)
            statistics.append((mean.detach(), sigma.detach()))
            h, mfs = (out - mean) / sigma, None
        loss = _loss(net, _outputs(layers[-1], h, mfs), y)
        penalty = sum(reg * (w ** 2).sum() for reg, w in zip(regs, weights) if reg)
        objective = (loss + penalty) / scale
        last.update(gradients=torch.autograd.grad(objective, weights),
                    objective=objective.detach(), loss=float(loss.detach()),
                    weights=[w.detach().clone() for w in weights], statistics=statistics)

    def closure():
        evaluate()
        for w, gradient in zip(weights, last["gradients"]):
            w.grad = gradient.clone()
        return last["objective"]

    # One iteration per call. By default, max_eval would end the line search at once
    optimizer = torch.optim.LBFGS(weights, lr=1.0, max_iter=1, max_eval=100, history_size=50,
                                  tolerance_grad=0.0, tolerance_change=0.0,
                                  line_search_fn="strong_wolfe")
    for _ in range(epochs):
        for layer, number in zip(layers[1:], sigmas[1:]):
            _place(layer, n_sigmas=number)
        before = [w.detach().clone() for w in weights]
        optimizer.step(closure)
        evaluate()  # normally the last point of the line search, already known
        for layer, (mean, sigma), number in zip(layers[1:], last["statistics"], sigmas[1:]):
            _place(layer, mean, sigma, number)
        if keep.update(_report(net, last["loss"], y), keep_last=True) or not math.isfinite(
                last["loss"]) or all(torch.equal(w, old) for w, old in zip(weights, before)):
            break
    for weight in weights:
        weight.grad = None


def _train_full_batch(net, x, y, keep, method, epochs, lr, regs, relative, center,
                      pinv) -> None:
    layers = net.layers
    first = _InputMFs(layers[0], x)
    trained = list(layers) if method == "rprop" else list(layers[:-1])
    if method != "als" and trained:
        optimizer = torch.optim.Rprop([layer.weight for layer in trained], lr=lr,
                                      etas=(0.5, 1.2), step_sizes=(1e-6, lr),
                                      foreach=_foreach(x))
    if method == "rprop_ls" and len(layers) == 1:
        epochs = 1  # the least-squares solution is final
    for epoch in range(epochs):
        with torch.set_grad_enabled(method != "als"):
            h = _align(net, x, first, rescale=method == "als")
            if method == "rprop":
                out = _outputs(layers[-1], h, first if len(layers) == 1 else None)
            else:
                b = first[:] if len(layers) == 1 else layers[-1].design(h)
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


def _align(net: NFKN, x: Tensor, first: _InputMFs, rescale: bool) -> Tensor:
    """
    Forward pass up to the last layer that also moves the MFs along.

    The MFs of all layers after the first are matched to the preceding
    outputs. Returns the inputs of the last layer, differentiable with respect
    to the hidden weights.
    """
    for this, following in zip(net.layers[:-1], net.layers[1:]):
        if rescale:
            with torch.no_grad():
                out = _outputs(this, x, first)
                lo, hi = out.amin(0), out.amax(0)
                this.add_offset(-lo)
                this.weight /= torch.where(hi > lo, hi - lo, 1.0)[:, None]
        x, first = _outputs(this, x, first), None
        # After rescaling, the range is [0, 1] up to rounding. Using the actual
        # ends keeps the extreme points exactly on the outer knots.
        following.set_ranges(x)
    return x
