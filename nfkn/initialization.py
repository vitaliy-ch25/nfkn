"""
nfkn.initialization: Initialization of the Hidden Layers

Main Function:
--------------
- initialize : Set the weights of all hidden layers, one after the other

Methods:
--------
- svd        : Singular vectors of the MF matrix, deterministic
- linear     : Straight-line synapses. A single neuron starts as the sum of its
               scaled inputs, deterministic. With several neurons, the slopes
               form a random orthogonal matrix
- orthogonal : Random orthonormal weight vectors
- auto       : "linear" for a layer with a single neuron, "svd" otherwise

References:
-----------
- svd        : Kolodyazhniy et al. (2007), IJUFKS 15(5), Sec. 4.3;
               Kolodyazhniy (2011), FCTA 2011, Sec. 3
- linear     : Kolodyazhniy (2011), FCTA 2011, Sec. 3, for a single neuron
- orthogonal : Saxe et al. (2014), ICLR 2014
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from .network import BLOCK_ROWS, STORED_BYTES, NFKN, NFNLayer

METHODS = ("auto", "svd", "linear", "orthogonal")


@torch.no_grad()
def initialize(net: NFKN, x: Tensor, init: str | Sequence[str] = "auto", seed: int = 0,
               autosize: bool = False) -> None:
    """
    Set the hidden weights layer by layer, and the MF ranges of the next layer.

    The MF centers of the first layer have to be set beforehand.

    Parameters
    ----------
        net : NFKN
        x : Tensor
            Training inputs, one row per sample.
        init : str or sequence of str
            "auto", "svd", "linear" or "orthogonal", one value for all hidden
            layers or one per hidden layer.
        seed : int
            For "orthogonal", and "linear" with several neurons.
        autosize : bool
            Reduce hidden layers to the number of neurons that "svd" can provide.
    """
    hidden = net.layers[:-1]
    methods = [init] * len(hidden) if isinstance(init, str) else list(init)
    if len(methods) != len(hidden):
        raise ValueError(f"init must be one value or {len(hidden)} values, one per hidden layer.")
    for method in [init] if isinstance(init, str) else methods:
        if method not in METHODS:
            raise ValueError(f"Unknown initialization {method!r}.")
    if autosize and hidden and not {"auto", "svd"} & set(methods):
        raise ValueError("autosize=True requires init='auto' or 'svd' in at least one layer.")
    generator = torch.Generator().manual_seed(seed)
    n_features = x.shape[1]
    first = 0  # x holds the inputs of this layer
    for i, method in enumerate(methods):
        layer = net.layers[i]  # not from a list, because autosize replaces layers
        if method == "auto":
            method = "linear" if layer.n_outputs == 1 else "svd"
        if method == "svd":
            w = _svd(layer, lambda: _inputs(net.layers[first:i], x), len(x), i + 1, n_features,
                     autosize)
            if len(w) < layer.n_outputs:
                _reduce(net, i, len(w))
        elif method == "linear":
            w = _linear(layer, i + 1, generator)
        else:
            w = torch.empty(layer.weight.shape, dtype=torch.float64)
            torch.nn.init.orthogonal_(w, generator=generator)
        layer.weight.copy_(w.to(layer.weight.dtype))  # some GPUs have no 64 bits
        if len(x) * layer.n_outputs * x.element_size() <= STORED_BYTES:
            x, first = torch.cat(list(_inputs(net.layers[first : i + 1], x))), i + 1
        ranges = [torch.stack([z.amin(0), z.amax(0)])
                  for z in _inputs(net.layers[first : i + 1], x)]
        net.layers[i + 1].set_ranges(torch.cat(ranges))


def _inputs(layers, x: Tensor):
    """Outputs of successive layers, block by block, so that they are not kept for all rows."""
    for block in x.split(BLOCK_ROWS):
        for layer in layers:
            block = layer(block)
        yield block


def _svd(layer: NFNLayer, inputs, n_samples: int, number: int, n_features: int,
         autosize: bool) -> Tensor:
    """
    Leading right singular vectors of the centered design matrix.

    These PCA loadings are computed as eigenvectors of the covariance matrix,
    which is added up block by block over all rows to save memory.
    Their sign is arbitrary and is fixed here to make the result reproducible.
    There are as many of them as the matrix has linearly independent columns;
    more neurons in a layer raise an error or, with ``autosize``, are left out.
    """
    # In 64 bits, which some GPUs do not have
    weight = layer.weight
    device = weight.device if weight.dtype == torch.float64 else "cpu"

    def blocks():
        return (layer.design(block).to(device).double() for block in inputs())

    mean = sum(b.sum(0) for b in blocks()) / n_samples
    covariance = sum((b - mean).T @ (b - mean) for b in blocks()).cpu()
    values, vectors = torch.linalg.eigh(covariance)
    # Rounding of the covariance matrix, and of MF values in 32 bits, which enters squared
    eps, eps_mfs = (torch.finfo(dtype).eps for dtype in (values.dtype, weight.dtype))
    tolerance = max(eps * max(n_samples, len(values)), eps_mfs**2 * len(values))
    rank = int((values > values[-1] * tolerance).sum())
    if layer.n_outputs > rank and not (autosize and rank):
        raise ValueError(
            f"SVD initialization allows at most {rank} neurons in hidden layer {number}, got "
            f"{layer.n_outputs} (n_features = {n_features}, n_samples = {n_samples}). Use "
            "fewer neurons, more MFs per input, autosize=True, or init='orthogonal'.")
    v = vectors.flip(1)[:, : min(layer.n_outputs, rank)]
    largest = v.gather(0, v.abs().argmax(0, keepdim=True))
    return (v * torch.sign(largest)).T


def _reduce(net: NFKN, i: int, n: int) -> None:
    """Leave n neurons in hidden layer i, which are the inputs of the next layer."""
    layer, after = net.layers[i], net.layers[i + 1]
    layer.n_outputs = n
    layer.weight = torch.nn.Parameter(layer.weight[:n].clone())
    layer.unknown = layer.unknown[:n].clone()
    net.layers[i + 1] = NFNLayer(n, after.n_outputs, after.n_mfs[:n], after.order[:n],
                                 dtype=after.weight.dtype, device=after.weight.device)


def _linear(layer: NFNLayer, number: int, generator: torch.Generator) -> Tensor:
    """
    Straight-line synapses: the weights rise or fall linearly over the MFs.

    This holds within the range and for MF orders 2 to 4. A single neuron gets
    weights from 0 to 1 and computes the sum of the scaled inputs. With several
    neurons, the weights go from -a to a, where the values a form a random
    orthogonal matrix with one row per neuron and one column per input.
    """
    if layer.n_outputs == 1:
        lowest, a = 0.0, torch.ones(1, layer.n_inputs, dtype=torch.float64)
    elif layer.n_inputs == 1:
        raise ValueError(
            f"Linear initialization of hidden layer {number} gives {layer.n_outputs} neurons that "
            "differ only by a factor, because the layer has a single input. Use init='svd' or "
            "init='orthogonal' for this layer.")
    else:
        lowest, a = -1.0, torch.empty(layer.n_outputs, layer.n_inputs, dtype=torch.float64)
        torch.nn.init.orthogonal_(a, generator=generator)
    line = [torch.linspace(lowest, 1, len(c), dtype=a.dtype) for c in layer.centers]
    return torch.cat([a[:, i : i + 1] * v for i, v in enumerate(line)], 1)
