"""
nfkn.network: Layers and Networks

This module defines the layers of neo-fuzzy neurons and the network composed
of them.

Classes:
--------
- NFNLayer : Layer of neo-fuzzy neurons with shared MFs
- NFKN     : Neuro-fuzzy Kolmogorov's network with one or more layers
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .basis import (
    ORDERS,
    active_mfs,
    bspline_basis,
    category_basis,
    uniform_centers,
)

BLOCK_ROWS = 20000  # rows evaluated at once when no gradients are needed
STORED_BYTES = 10**9  # largest intermediate result that is kept for all rows


def _per_input(value, n_inputs: int, name: str) -> list:
    """Expand a scalar to all inputs, or check the length of a sequence."""
    if value is None or isinstance(value, int):
        return [value] * n_inputs
    value = list(value)
    if len(value) != n_inputs:
        raise ValueError(f"{name}: expected {n_inputs} values, one per input, got {len(value)}.")
    return value


class NFNLayer(nn.Module):
    """
    A layer of neo-fuzzy neurons, y_j = sum_i f_{j,i}(x_i).

    Each synapse is f(x) = sum_k mu_k(x) w_k, a set of fuzzy rules with constant
    consequents w_k. Outside the range of its MFs it is constant or, for MF
    orders 3 and 4, levels off within one or two center spacings.

    A missing value (NaN) or a category that does not occur in the training data
    activates none of these rules, but the rule "IF x is unknown THEN w", whose
    consequents are in ``unknown``, one row per neuron and one column per input.
    They are zero for a new layer.

    The MFs of an input are shared by all neurons. Their number and order can
    differ between inputs. The nodes are linear, there is no bias.

    Parameters
    ----------
        n_inputs, n_outputs : int
        n_mfs : int, None or a sequence with one entry per input
            Number of equidistant MF centers over the range of the input. Orders 3
            and 4 add two marginal MFs. ``None`` is allowed for order 1 only and
            gives one box per distinct training value, for categorical inputs.
        order : int or a sequence with one entry per input
            MF order: 1 (box), 2 (triangular), 3 (quadratic) or 4 (cubic).
    """

    def __init__(self, n_inputs: int, n_outputs: int, n_mfs=5, order=2, *,
                 dtype=None, device=None):
        super().__init__()
        self.n_inputs, self.n_outputs = n_inputs, n_outputs
        self.n_mfs = _per_input(n_mfs, n_inputs, "n_mfs")
        self.order = _per_input(order, n_inputs, "order")
        for m, q in zip(self.n_mfs, self.order):
            if q not in ORDERS:
                raise ValueError(f"MF order must be one of {ORDERS}, got {q}.")
            if m is None and q != 1:
                raise ValueError("n_mfs=None (one MF per category) requires order 1.")
            if m is not None and m < 2:
                raise ValueError("At least 2 MFs per input are required.")
        self._kw = {"dtype": dtype or torch.float64, "device": device}
        self.centers: list[Tensor] = [
            torch.zeros(0, **self._kw) if m is None else uniform_centers(
                torch.zeros(1, **self._kw), torch.ones(1, **self._kw), m, q)[0]
            for m, q in zip(self.n_mfs, self.order)
        ]
        self.uniform = [True] * n_inputs  # equidistant centers, see set_centers
        self._regroup()
        self.weight = nn.Parameter(torch.zeros(n_outputs, self.n_weights, **self._kw))
        self.register_buffer("unknown", torch.zeros(n_outputs, n_inputs, **self._kw))

    # -- membership functions -------------------------------------------------

    @property
    def n_functions(self) -> int:
        """Total number of MFs, i.e. of fuzzy rules of this layer."""
        return sum(len(c) for c in self.centers)

    @property
    def weights_per_input(self) -> list[int]:
        """Weights per neuron and input, one per MF."""
        return [len(c) for c in self.centers]

    @property
    def n_weights(self) -> int:
        """Number of weights per neuron, i.e. of columns of the design matrix."""
        return sum(self.weights_per_input)

    @property
    def owner(self) -> Tensor:
        """Input that each column of the design matrix belongs to, shape (n_weights,)."""
        # On the CPU: wrong results on an Intel Arc 140V with PyTorch 2.16
        owner = torch.repeat_interleave(torch.tensor(self.weights_per_input))
        return owner.to(self.weight.device)

    def _kind(self, i: int) -> tuple[int, bool, bool]:
        return self.order[i], self.n_mfs[i] is None, self.uniform[i]

    def _regroup(self) -> None:
        """Group inputs with equal order and MF count for joint evaluation."""
        groups: dict[tuple, list[int]] = {}
        for i, c in enumerate(self.centers):
            groups.setdefault((self._kind(i), len(c)), []).append(i)
        start = torch.tensor([0, *self.weights_per_input]).cumsum(0)
        device = self.centers[0].device
        self._groups, position = [], []
        for (kind, k), idx in groups.items():
            self._groups.append((kind, torch.tensor(idx, device=device),
                                 torch.stack([self.centers[i] for i in idx])))
            position += [int(start[i]) + j for i in idx for j in range(k)]
        # Column of the grouped matrix that holds each function in input order
        self._columns = torch.argsort(torch.tensor(position, dtype=torch.long)).to(device)
        self._ordered = len(groups) == 1

    def set_ranges(self, x: Tensor, keep_free: bool = False) -> None:
        """
        Place the MFs evenly over the range of each column of x, ignoring NaN.

        With ``keep_free``, inputs with centers from :meth:`set_centers` stay unchanged.
        """
        x = x.detach()
        # Block by block, because torch.where makes a copy
        lo = torch.stack([torch.where(torch.isnan(block), torch.inf, block).amin(0)
                          for block in x.split(BLOCK_ROWS)]).amin(0)
        hi = torch.stack([torch.where(torch.isnan(block), -torch.inf, block).amax(0)
                          for block in x.split(BLOCK_ROWS)]).amax(0)
        empty = lo > hi
        lo, hi = torch.where(empty, 0.0, lo), torch.where(empty, 1.0, hi)
        if not (torch.isfinite(lo).all() and torch.isfinite(hi).all()):
            raise ValueError("Infinite values are not allowed in the training data.")
        resized = False
        for i, (m, q) in enumerate(zip(self.n_mfs, self.order)):
            if keep_free and not self.uniform[i]:
                continue
            if m is None:
                column = x[:, i].cpu()
                c = torch.unique(column[~torch.isnan(column)]).to(x.device)
                c = c if len(c) else lo[i : i + 1]
                resized |= len(c) != len(self.centers[i])
            else:
                c = uniform_centers(lo[i : i + 1], hi[i : i + 1], m, q)[0]
            self.centers[i], self.uniform[i] = c, True
        self._regroup()
        if resized:
            self.weight = nn.Parameter(torch.zeros(self.n_outputs, self.n_weights, **self._kw))

    def set_centers(self, i: int, centers) -> None:
        """
        Place the triangular MFs of input i freely. Meant for the first layer.

        The active MFs are then searched instead of calculated by a division.
        :func:`nfkn.train` keeps these centers in the first layer, while it always
        places the MFs of the following layers itself.
        """
        c = torch.as_tensor(centers, dtype=self.weight.dtype, device=self.weight.device)
        if self.n_mfs[i] is None or self.order[i] != 2:
            raise ValueError("Only triangular MFs (order 2) can have any centers.")
        if c.shape != self.centers[i].shape or not (c[1:] > c[:-1]).all():
            raise ValueError(f"Expected {len(self.centers[i])} increasing centers.")
        self.centers[i], self.uniform[i] = c.clone(), False
        self._regroup()

    def design(self, x: Tensor) -> Tensor:
        """MF values of all inputs, which multiply the weights, shape (N, n_weights)."""
        # index_select, because x[:, idx] is reported to fail on some integrated Intel GPUs
        if self._ordered:  # one group with all inputs
            kind, _, c = self._groups[0]
            return _design(x, c, *kind).flatten(1)
        parts = [_design(x.index_select(1, idx), c, *kind).flatten(1)
                 for kind, idx, c in self._groups]
        return torch.cat(parts, 1).index_select(1, self._columns)

    def active(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Columns and values of the entries of the design matrix that can be nonzero."""
        start = torch.tensor([0, *self.weights_per_input]).cumsum(0).to(x.device)
        index, values = [], []
        for kind, idx, c in self._groups:
            j, v = active_mfs(x.index_select(1, idx), c, *kind)
            index.append((j + start.index_select(0, idx)[:, None]).flatten(1))
            values.append(v.flatten(1))
        return torch.cat(index, 1), torch.cat(values, 1)

    def is_unknown(self, x: Tensor) -> Tensor:
        """True for missing values and unknown categories, shape (N, n_inputs)."""
        unknown = torch.isnan(x)
        for i, m in enumerate(self.n_mfs):
            if m is None:
                _, known = active_mfs(x[:, i : i + 1], self.centers[i][None], 1, categorical=True)
                unknown[:, i] = known[:, 0, 0] == 0
        return unknown

    def forward(self, x: Tensor) -> Tensor:
        """Outputs of the neurons. Without gradients, block by block to save memory."""
        if torch.is_grad_enabled() or len(x) <= BLOCK_ROWS:
            return self.design(x) @ self.weight.T + self.is_unknown(x).to(x.dtype) @ self.unknown.T
        return _by_blocks(self, x, self.n_outputs)

    @torch.no_grad()
    def synapse_means(self, mean: Tensor) -> Tensor:
        """Mean output of each synapse, shape as ``unknown``, for given mean MF values."""
        parts = (self.weight * mean).split(self.weights_per_input, 1)
        return torch.stack([part.sum(1) for part in parts], 1)

    @torch.no_grad()
    def add_offset(self, offset: Tensor) -> None:
        """
        Add a constant to each output, distributed equally over the inputs.

        Exact for complete rows, because the MFs of each input sum to 1.
        """
        self.weight += offset[:, None] / self.n_inputs

    # -- inspection -----------------------------------------------------------

    def input_slice(self, i: int) -> slice:
        """Columns of the weight matrix that belong to input i."""
        start = sum(self.weights_per_input[:i])
        return slice(start, start + self.weights_per_input[i])

    @torch.no_grad()
    def synapse(self, i: int, x: Tensor) -> Tensor:
        """Outputs f_{j,i}(x) of the synapses of input i, shape (N, n_outputs)."""
        x = torch.as_tensor(x, dtype=self.weight.dtype, device=self.weight.device).reshape(-1, 1)
        b = _design(x, self.centers[i][None], *self._kind(i))[:, 0]
        out = b @ self.weight[:, self.input_slice(i)].T
        known = b.sum(1, keepdim=True) > 0
        return torch.where(known, out, self.unknown[:, i])

    # The centers depend on the training data and are part of the state
    def get_extra_state(self):
        return {"centers": [c.clone() for c in self.centers], "uniform": list(self.uniform)}

    def set_extra_state(self, state) -> None:
        self.centers = [c.clone() for c in state["centers"]]
        self.uniform = list(state.get("uniform", [True] * self.n_inputs))
        self._regroup()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        w = state_dict.get(prefix + "weight")
        if w is not None and w.shape != self.weight.shape:  # categorical inputs
            self.weight = nn.Parameter(torch.zeros_like(w))
        if w is not None:  # saved by version 0.1
            state_dict.setdefault(prefix + "unknown", torch.zeros_like(self.unknown))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        self.centers = [fn(c) for c in self.centers]
        self._kw = {"dtype": self.weight.dtype, "device": self.weight.device}
        self._regroup()
        return self

    def extra_repr(self) -> str:
        return f"{self.n_inputs}, {self.n_outputs}, n_mfs={self.n_mfs}, order={self.order}"


def _by_blocks(f, x: Tensor, n_outputs: int) -> Tensor:
    """f(x), block by block. Joining the blocks at the end would need twice the memory."""
    out = x.new_empty(len(x), n_outputs)
    for rows, block in zip(out.split(BLOCK_ROWS), x.split(BLOCK_ROWS)):
        rows.copy_(f(block))
    return out


def _design(x: Tensor, centers: Tensor, order: int, categorical: bool, uniform: bool):
    if categorical:
        return category_basis(x, centers)
    return bspline_basis(x, centers, order, uniform)


class NFKN(nn.Module):
    """
    Network of one or more layers of neo-fuzzy neurons with linear nodes.

    Parameters
    ----------
        layer_sizes : sequence of int
            Number of inputs, of neurons in each hidden layer, and of outputs.
            ``[d, Q]`` has a single layer, ``[d, n, Q]`` is the classic FKN/NFKN.
        n_mfs, order : int, or a sequence with one entry per layer
            Every entry is passed to :class:`NFNLayer`, so it can again be a
            sequence with one value per input of that layer.
        output_activation : None, "logsig" or "softmax"
            For classification only: "logsig" (logistic sigmoid) with a single
            output for two classes, "softmax" with one output per class for three
            or more classes. All other nodes are always linear.
    """

    def __init__(self, layer_sizes: Sequence[int], n_mfs=5, order=2, *,
                 output_activation=None, dtype=None, device=None):
        super().__init__()
        self.output_activation = output_activation
        sizes = [int(n) for n in layer_sizes]
        if len(sizes) < 2 or min(sizes) < 1:
            raise ValueError("layer_sizes needs at least [n_inputs, n_outputs], all positive.")
        if output_activation not in (None, "logsig", "softmax"):
            raise ValueError(f"Unknown output activation {output_activation!r}.")
        if output_activation == "logsig" and sizes[-1] != 1:
            raise ValueError("'logsig' is for two classes and requires a single output.")
        if output_activation == "softmax" and sizes[-1] < 3:
            raise ValueError("'softmax' requires at least 3 outputs. For two classes, use "
                             "'logsig' with a single output.")
        n_layers = len(sizes) - 1
        n_mfs = _per_layer(n_mfs, n_layers, "n_mfs")
        order = _per_layer(order, n_layers, "order")
        self.layers = nn.ModuleList(
            NFNLayer(sizes[i], sizes[i + 1], n_mfs[i], order[i],
                     dtype=dtype, device=device)
            for i in range(n_layers)
        )
        for layer in self.layers[1:]:
            if 1 in layer.order:
                raise ValueError("Order 1 is only available for the network inputs: boxes are "
                                 "flat, so the preceding layers could not be trained.")

    @property
    def n_rules(self) -> int:
        """Total number of fuzzy rules, one per MF."""
        return sum(layer.n_functions for layer in self.layers)

    def linear_output(self, x: Tensor) -> Tensor:
        """Sums of the output nodes, i.e. before the output activation."""
        if not torch.is_grad_enabled() and len(x) > BLOCK_ROWS:  # never all hidden outputs
            return _by_blocks(self.linear_output, x, self.layers[-1].n_outputs)
        for layer in self.layers:
            x = layer(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        out = self.linear_output(x)
        if self.output_activation == "logsig":
            return torch.sigmoid(out)
        if self.output_activation == "softmax":
            return torch.softmax(out, 1)
        return out


def _per_layer(value, n_layers: int, name: str) -> list:
    if value is None or isinstance(value, int):
        return [value] * n_layers
    value = list(value)
    if len(value) != n_layers:
        raise ValueError(f"{name}: expected {n_layers} entries, one per layer, got {len(value)}.")
    return value
