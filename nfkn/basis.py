"""
nfkn.basis: Membership Functions

This module evaluates the membership functions (MFs) of the synapses. All
functions work on a whole batch of rows and inputs at once and are
differentiable with respect to x.

B-spline MFs:
-------------
- bspline_basis   : MFs of order 1 (box) to 4 (cubic)
- uniform_centers : Equidistant MF centers for a given range

Special Cases:
--------------
- category_basis          : One box per category for categorical inputs
- linear_consequent_basis : MFs times linear consequents (synapse order 1)

Notes:
------
- For every input, the MFs sum to 1 at any x
- Missing values (NaN) give zero for all MFs
- Outside the range, the outermost MFs hold the value 1
"""

from __future__ import annotations

import torch
from torch import Tensor

ORDERS = (1, 2, 3, 4)


def n_functions(m: int, order: int) -> int:
    """Number of MFs for ``m`` centers, including the two marginal MFs."""
    return m + 2 if order > 2 else m


def uniform_centers(lo: Tensor, hi: Tensor, m: int, order: int) -> Tensor:
    """
    Equidistant centers spanning [lo, hi]; shape (g,) -> (g, n_functions).

    For orders 3 and 4 the first and last center lie outside the range.
    A range of zero width is widened to avoid division by zero.
    """
    if m < 2:
        raise ValueError("At least 2 MFs per input are required.")
    tiny = 1e-12 * torch.maximum(torch.maximum(lo.abs(), hi.abs()), torch.ones_like(lo))
    width = torch.where(hi - lo > tiny, hi - lo, torch.ones_like(lo))
    first, last = (-1, m) if order > 2 else (0, m - 1)
    steps = torch.arange(first, last + 1, dtype=lo.dtype, device=lo.device)
    return lo[:, None] + steps * (width / (m - 1))[:, None]


def bspline_basis(x: Tensor, centers: Tensor, order: int) -> Tensor:
    """
    MF values for ``g`` inputs that share the same order and number of MFs.

    Parameters
    ----------
        x : (N, g) input values, may contain NaN.
        centers : (g, k) increasing centers, one row per input; equidistant for
            orders 3 and 4.
        order : 1, 2, 3 or 4.

    Returns
    -------
        (N, g, k) tensor of MF values.
    """
    missing = torch.isnan(x)
    c = centers.detach()
    # Any finite placeholder will do, the result is masked below
    x = torch.where(missing, c[:, 0], x)
    if order == 1:
        b = _boxes(x, c)
    elif order == 2:
        b = _triangles(x, c)
    elif order in (3, 4):
        b = _smooth(x, c, order)
    else:
        raise ValueError(f"MF order must be one of {ORDERS}, got {order}.")
    return b * (~missing)[..., None]


def category_basis(x: Tensor, categories: Tensor) -> Tensor:
    """One box per known category; missing and unknown values activate none."""
    return (x[..., None] == categories).to(x.dtype)


def linear_consequent_basis(x: Tensor, centers: Tensor, order: int) -> Tensor:
    """
    Functions of a synapse with linear consequents: mu_k and mu_k u_k.

    u_k is the distance of x from center k in units of the center spacing.
    The same formula holds everywhere. Outside the range the outermost MF
    stays at 1, so that only its own linear consequent remains (for orders 3
    and 4 after the MFs have blended over within one or two spacings).

    Returns a (N, g, 2 k) tensor, zero for missing values.
    """
    c = centers.detach()
    h = c[:, 1:2] - c[:, :1]
    b = bspline_basis(x, c, order)
    x = torch.where(torch.isnan(x), c[:, 0], x)
    u = (x[..., None] - c) / h
    return torch.cat([b, torch.where(b > 0, b * u, 0.0)], -1)


def _boxes(x: Tensor, c: Tensor) -> Tensor:
    """Boxes with borders halfway between centers; 0.5 / 0.5 on a border."""
    k = c.shape[1]
    borders = (c[:, :-1] + c[:, 1:]) / 2
    above = (x[..., None] > borders).sum(-1)
    at_or_above = (x[..., None] >= borders).sum(-1)
    one_hot = torch.nn.functional.one_hot
    return ((one_hot(above, k) + one_hot(at_or_above, k)) / 2).to(x.dtype)


def _triangles(x: Tensor, c: Tensor) -> Tensor:
    """Triangles as differences of ReLU ramps between neighboring centers."""
    # Infinite inputs belong to the outermost MFs; finite ones are unchanged.
    # ReLU rather than clamp: at a knot it returns the left slope, not zero.
    x = torch.where(x.isinf(), torch.where(x > 0, c[:, -1], c[:, 0]), x)
    s = (x[..., None] - c[:, :-1]) / (c[:, 1:] - c[:, :-1])
    ramp = torch.relu(s) - torch.relu(s - 1)
    one = torch.ones_like(ramp[..., :1])
    zero = torch.zeros_like(one)
    return torch.cat([one, ramp], -1) - torch.cat([ramp, zero], -1)


def _smooth(x: Tensor, c: Tensor, order: int) -> Tensor:
    """
    Quadratic and cubic B-splines on equidistant centers, in closed form.

    With a = |x - c| / h, the function around center c is
    (relu(3/2 - a)^2 - 3 relu(1/2 - a)^2) / 2 for order 3 and
    (relu(2 - a)^3 - 4 relu(1 - a)^3) / 6 for order 4.
    The two outermost functions are the sums of all functions that would
    follow further outside, so that they rise to 1 and stay there.
    """
    h = c[:, 1] - c[:, 0]
    a = ((x[..., None] - c[:, 1:-1]) / h[:, None]).abs()
    v = torch.stack([(x - c[:, 0]) / h, (c[:, -1] - x) / h], -1)
    v = v.clamp(min=-0.5 if order == 3 else -1.0)  # from here on exactly 1
    if order == 3:
        inner = (_ramp(1.5 - a, 2) - 3 * _ramp(0.5 - a, 2)) / 2
        outer = (_ramp(1.5 - v, 2) - 2 * _ramp(0.5 - v, 2)) / 2
    else:
        inner = (_ramp(2 - a, 3) - 4 * _ramp(1 - a, 3)) / 6
        outer = (_ramp(2 - v, 3) - 3 * _ramp(1 - v, 3) + 3 * _ramp(-v, 3)) / 6
    return torch.cat([outer[..., :1], inner, outer[..., 1:]], -1)


def _ramp(z: Tensor, power: int) -> Tensor:
    r = torch.relu(z)
    return r * r if power == 2 else r * r * r
