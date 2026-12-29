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
    bspline_basis,
    category_basis,
    linear_consequent_basis,
    uniform_centers,
)

BLOCK_ROWS = 20000  # rows evaluated at once when no gradients are needed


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

    A synapse of order 0 has constant consequents,
    f(x) = sum_k mu_k(x) w_k. A synapse of order 1 has linear (first-order
    Takagi-Sugeno) consequents, f(x) = sum_k mu_k(x) (w_k + v_k u_k), where
    u_k = (x - c_k) / h is the distance from the MF center in units of the
    center spacing. In this form a synapse is stretched along with its MFs
    whenever these are moved to a new range.

    Outside the range of its MFs, a synapse of order 0 is constant or, for
    MF orders 3 and 4, levels off within one or two center spacings. In a
    synapse of order 1, the linear consequent of the outermost MF continues.

    The MFs of an input are shared by all neurons. Their number and order and
    the synapse order can differ between inputs. The nodes are linear, there
    is no bias.

    Parameters
    ----------
        n_inputs, n_outputs : int
        n_mfs : int, None or a sequence with one entry per input
            Number of equidistant MF centers over the range of the input. Orders 3
            and 4 add two marginal MFs. ``None`` is allowed for order 1 only and
            gives one box per distinct training value, for categorical inputs.
            A category that does not occur in the training data gives zero output.
        order : int or a sequence with one entry per input
            MF order: 1 (box), 2 (triangular), 3 (quadratic) or 4 (cubic).
        synapse_order : int or a sequence with one entry per input
            0 (constant consequents) or 1 (linear consequents).
    """

    def __init__(self, n_inputs: int, n_outputs: int, n_mfs=5, order=2, synapse_order=0,
                 *, dtype=None, device=None):
        super().__init__()
        self.n_inputs, self.n_outputs = n_inputs, n_outputs
        self.n_mfs = _per_input(n_mfs, n_inputs, "n_mfs")
        self.order = _per_input(order, n_inputs, "order")
        self.synapse_order = _per_input(synapse_order, n_inputs, "synapse_order")
        for m, q, p in zip(self.n_mfs, self.order, self.synapse_order):
            if p not in (0, 1):
                raise ValueError(f"synapse_order must be 0 or 1, got {p}.")
            if m is None and p != 0:
                raise ValueError("Categorical inputs (n_mfs=None) require synapse_order 0.")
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
        self._regroup()
        self.weight = nn.Parameter(torch.zeros(n_outputs, self.n_weights, **self._kw))

    # -- membership functions -------------------------------------------------

    @property
    def n_functions(self) -> int:
        """Total number of MFs, i.e. of fuzzy rules of this layer."""
        return sum(len(c) for c in self.centers)

    @property
    def weights_per_input(self) -> list[int]:
        """Weights per neuron and input; order-1 synapses have two per MF."""
        return [len(c) * (1 + p) for c, p in zip(self.centers, self.synapse_order)]

    @property
    def n_weights(self) -> int:
        """Number of weights per neuron, i.e. of columns of the design matrix."""
        return sum(self.weights_per_input)

    def _kind(self, i: int) -> tuple[int, int, bool]:
        return self.order[i], self.synapse_order[i], self.n_mfs[i] is None

    def _regroup(self) -> None:
        """Group inputs with equal order and MF count for joint evaluation."""
        groups: dict[tuple, list[int]] = {}
        for i, c in enumerate(self.centers):
            groups.setdefault((self._kind(i), len(c)), []).append(i)
        start = torch.tensor([0, *self.weights_per_input]).cumsum(0)
        self._groups, position = [], []
        for (kind, k), idx in groups.items():
            self._groups.append((kind, idx, torch.stack([self.centers[i] for i in idx])))
            position += [int(start[i]) + j for i in idx for j in range(k * (1 + kind[1]))]
        # Marks the columns with the plain MFs, which sum to 1 for each input
        self._constant = torch.cat([
            torch.arange(len(c) * (1 + p)) < len(c)
            for c, p in zip(self.centers, self.synapse_order)]).to(self.centers[0].device)
        # Column of the grouped matrix that holds each function in input order
        self._columns = torch.argsort(torch.tensor(position, dtype=torch.long))
        self._ordered = len(groups) == 1

    def set_ranges(self, x: Tensor) -> None:
        """Place the MFs over the range of each column of x, ignoring NaN."""
        x = x.detach()
        missing = torch.isnan(x)
        lo = torch.where(missing, torch.inf, x).amin(0)
        hi = torch.where(missing, -torch.inf, x).amax(0)
        empty = lo > hi
        lo, hi = torch.where(empty, 0.0, lo), torch.where(empty, 1.0, hi)
        if not (torch.isfinite(lo).all() and torch.isfinite(hi).all()):
            raise ValueError("Infinite values are not allowed in the training data.")
        resized = False
        for i, (m, q) in enumerate(zip(self.n_mfs, self.order)):
            if m is None:
                c = torch.unique(x[~missing[:, i], i])
                c = c if len(c) else lo[i : i + 1]
                resized |= len(c) != len(self.centers[i])
            else:
                c = uniform_centers(lo[i : i + 1], hi[i : i + 1], m, q)[0]
            self.centers[i] = c
        self._regroup()
        if resized:
            self.weight = nn.Parameter(torch.zeros(self.n_outputs, self.n_weights, **self._kw))

    def design(self, x: Tensor) -> Tensor:
        """
        Matrix that multiplies the weights, shape (N, n_weights).

        For each input it holds the MF values mu_k, followed by mu_k u_k for
        synapses of order 1.
        """
        parts = [_design(x[:, idx], c, *kind).flatten(1) for kind, idx, c in self._groups]
        return parts[0] if self._ordered else torch.cat(parts, 1)[:, self._columns]

    def forward(self, x: Tensor) -> Tensor:
        """Outputs of the neurons. Without gradients, block by block to save memory."""
        if torch.is_grad_enabled() or len(x) <= BLOCK_ROWS:
            return self.design(x) @ self.weight.T
        return torch.cat([self.design(block) @ self.weight.T for block in x.split(BLOCK_ROWS)])

    @torch.no_grad()
    def add_offset(self, offset: Tensor) -> None:
        """
        Add a constant to each output, distributed equally over the inputs.

        Exact for complete rows, because the MFs of each input sum to 1.
        """
        self.weight += (offset[:, None] / self.n_inputs) * self._constant

    # -- inspection -----------------------------------------------------------

    def input_slice(self, i: int) -> slice:
        """Columns of the weight matrix that belong to input i."""
        start = sum(self.weights_per_input[:i])
        return slice(start, start + self.weights_per_input[i])

    @torch.no_grad()
    def synapse(self, i: int, x: Tensor) -> Tensor:
        """Outputs f_{j,i}(x) of the synapses of input i, shape (N, n_outputs)."""
        b = _design(x.reshape(-1, 1), self.centers[i][None], *self._kind(i))[:, 0]
        return b @ self.weight[:, self.input_slice(i)].T

    # The centers depend on the training data and are part of the state
    def get_extra_state(self):
        return {"centers": [c.clone() for c in self.centers]}

    def set_extra_state(self, state) -> None:
        self.centers = [c.clone() for c in state["centers"]]
        self._regroup()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        w = state_dict.get(prefix + "weight")
        if w is not None and w.shape != self.weight.shape:  # categorical inputs
            self.weight = nn.Parameter(torch.zeros_like(w))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        self.centers = [fn(c) for c in self.centers]
        self._kw = {"dtype": self.weight.dtype, "device": self.weight.device}
        self._regroup()
        return self

    def extra_repr(self) -> str:
        return (f"{self.n_inputs}, {self.n_outputs}, n_mfs={self.n_mfs}, order={self.order}, "
                f"synapse_order={self.synapse_order}")


def _design(x: Tensor, centers: Tensor, order: int, synapse_order: int, categorical: bool):
    if categorical:
        return category_basis(x, centers)
    if synapse_order == 1:
        return linear_consequent_basis(x, centers, order)
    return bspline_basis(x, centers, order)


class NFKN(nn.Module):
    """
    Network of one or more layers of neo-fuzzy neurons with linear nodes.

    Parameters
    ----------
        layer_sizes : sequence of int
            Number of inputs, of neurons in each hidden layer, and of outputs.
            ``[d, Q]`` has a single layer, ``[d, n, Q]`` is the classic FKN/NFKN.
        n_mfs, order, synapse_order : int, or a sequence with one entry per layer
            Every entry is passed to :class:`NFNLayer`, so it can again be a
            sequence with one value per input of that layer.
        output_activation : None, "logsig" or "softmax"
            For classification only: "logsig" (logistic sigmoid) with a single
            output for two classes, "softmax" with one output per class for three
            or more classes. All other nodes are always linear.
    """

    def __init__(self, layer_sizes: Sequence[int], n_mfs=5, order=2, synapse_order=0,
                 *, output_activation=None, dtype=None, device=None):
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
        synapse_order = _per_layer(synapse_order, n_layers, "synapse_order")
        self.layers = nn.ModuleList(
            NFNLayer(sizes[i], sizes[i + 1], n_mfs[i], order[i], synapse_order[i],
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
