"""
nfkn.initialization: Initialization of the Hidden Layers

Main Function:
--------------
- initialize : Set the weights of all hidden layers, one after the other

Methods:
--------
- svd        : Singular vectors of the MF matrix, deterministic
- linear     : Weights rising from 0 to 1 over the MFs of each input, for
               layers with a single neuron, deterministic
- orthogonal : Random orthonormal weight vectors

References:
-----------
- svd        : Kolodyazhniy et al. (2007), IJUFKS 15(5), Sec. 4.3;
               Kolodyazhniy (2011), FCTA 2011, Sec. 3
- linear     : Kolodyazhniy (2011), FCTA 2011, Sec. 3
- orthogonal : Saxe et al. (2014), ICLR 2014
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from .network import NFKN, NFNLayer

METHODS = ("svd", "linear", "orthogonal")


@torch.no_grad()
def initialize(net: NFKN, x: Tensor, init: str | Sequence[str] = "svd", seed: int = 0) -> None:
    """
    Set the hidden weights layer by layer, and the MF ranges of the next layer.

    The MF centers of the first layer have to be set beforehand.

    Parameters
    ----------
        net : NFKN
        x : Tensor
            Training inputs, one row per sample.
        init : str or sequence of str
            "svd", "linear" or "orthogonal", one value for all hidden layers or
            one per hidden layer.
        seed : int
            For "orthogonal" only.
    """
    hidden = net.layers[:-1]
    methods = [init] * len(hidden) if isinstance(init, str) else list(init)
    if len(methods) != len(hidden):
        raise ValueError(f"init must be one value or {len(hidden)} values, one per hidden layer.")
    for method in [init] if isinstance(init, str) else methods:
        if method not in METHODS:
            raise ValueError(f"Unknown initialization {method!r}.")
    generator = torch.Generator().manual_seed(seed)
    for i, (layer, method) in enumerate(zip(hidden, methods)):
        b = layer.design(x)
        if method == "svd":
            w = _svd(layer, b, i + 1, x.shape)
        elif method == "linear":
            w = _linear(layer, i + 1)
        else:
            w = torch.empty(layer.weight.shape, dtype=layer.weight.dtype)
            torch.nn.init.orthogonal_(w, generator=generator)
        layer.weight.copy_(w)
        x = b @ layer.weight.T
        net.layers[i + 1].set_ranges(x)


def _svd(layer: NFNLayer, b: Tensor, number: int, shape: Sequence[int]) -> Tensor:
    """
    Leading right singular vectors of the centered design matrix.

    These PCA loadings are computed as eigenvectors of the covariance matrix.
    Their sign is arbitrary and is fixed here to make the result reproducible.
    There are as many of them as the matrix has linearly independent columns;
    more neurons in a layer raise an error.
    """
    centered = b - b.mean(0)
    values, vectors = torch.linalg.eigh(centered.T @ centered)
    eps = torch.finfo(b.dtype).eps
    rank = int((values > values[-1] * eps * max(b.shape)).sum())
    if layer.n_outputs > rank:
        raise ValueError(
            f"SVD initialization allows at most {rank} neurons in hidden layer {number}, got "
            f"{layer.n_outputs} (n_features = {shape[1]}, n_samples = {shape[0]}). Use "
            "fewer neurons, more MFs per input, or init='orthogonal'.")
    v = vectors.flip(1)[:, : layer.n_outputs]
    largest = v.gather(0, v.abs().argmax(0, keepdim=True))
    return (v * torch.sign(largest)).T


def _linear(layer: NFNLayer, number: int) -> Tensor:
    """
    Weights rising linearly from 0 to 1 over the MFs of each input.

    With MF orders 2 to 4, every synapse is then a straight line within the
    range, and the neuron computes the sum of the scaled inputs. The slopes of
    linear consequents start at zero.
    """
    if layer.n_outputs != 1:
        raise ValueError(
            f"Linear initialization requires a single neuron, but hidden layer {number} has "
            f"{layer.n_outputs}. Use init='svd' or init='orthogonal' for this layer.")
    w = torch.zeros_like(layer.weight)
    for i, centers in enumerate(layer.centers):
        start, k = layer.input_slice(i).start, centers.numel()
        w[0, start : start + k] = torch.linspace(0, 1, k, dtype=w.dtype, device=w.device)
    return w
