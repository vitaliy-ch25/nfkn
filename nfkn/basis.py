"""
nfkn.basis: Membership Functions

This module evaluates the membership functions (MFs) of the synapses. All
functions work on a whole batch of rows and inputs at once and are
differentiable with respect to x.

B-spline MFs:
-------------
- bspline_basis   : MFs of order 1 (box) to 4 (cubic)
- active_mfs      : Only the MFs that are not zero, with their positions
- uniform_centers : Equidistant MF centers for a given range

Categorical Inputs:
-------------------
- category_basis : One box per category

Notes:
------
- For every input, the MFs sum to 1 at any x
- Missing values (NaN) give zero for all MFs
- Outside the range, the outermost MFs hold the value 1
- The position of the active MFs follows from a division by the center spacing.
  Triangular MFs can also have centers at any distance, which are then searched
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


def bspline_basis(x: Tensor, centers: Tensor, order: int, uniform: bool = True) -> Tensor:
    """
    MF values for ``g`` inputs that share the same order and number of MFs.

    Parameters
    ----------
        x : (N, g) input values, may contain NaN.
        centers : (g, k) increasing centers, one row per input.
        order : 1, 2, 3 or 4.
        uniform : True if the centers are equidistant. False requires order 2.

    Returns
    -------
        (N, g, k) tensor of MF values.
    """
    c = centers.detach()
    if order == 1:
        return _boxes(x, c)
    if order in (2, 3, 4):
        return _ActiveMFs.apply(x, c, order, uniform)
    raise ValueError(f"MF order must be one of {ORDERS}, got {order}.")


def category_basis(x: Tensor, categories: Tensor) -> Tensor:
    """One box per known category; missing and unknown values activate none."""
    if categories.shape[1] == 0:  # before the training data are known
        return x.new_zeros(*x.shape, 0)
    index, values = _active_category(x, categories)
    return x.new_zeros(*x.shape, categories.shape[1]).scatter_(-1, index, values)


@torch.no_grad()
def active_mfs(x: Tensor, centers: Tensor, order: int,
               categorical: bool = False, uniform: bool = True) -> tuple[Tensor, Tensor]:
    """
    Positions and values of the MFs that can be nonzero, both of shape (N, g, a).

    Adding up the values at their positions gives the same matrix as
    :func:`bspline_basis` or :func:`category_basis`. There are ``a = 1`` values for
    categories, 2 for order 1, and otherwise as many as the order.
    """
    if categorical:
        return _active_category(x, centers)
    if order == 1:
        index = torch.stack(_neighbors(x, centers), -1)
        return index, (~torch.isnan(x)).to(x.dtype)[..., None].expand(index.shape) / 2
    index, values, _ = _active_splines(x, centers, order, uniform)
    return index, values


def _active_category(x: Tensor, categories: Tensor) -> tuple[Tensor, Tensor]:
    """Position of the category in the sorted list, and 1 if it is known, otherwise 0."""
    index = torch.searchsorted(categories, x.T.contiguous()).clamp(max=categories.shape[1] - 1)
    return index.T[..., None], (categories.gather(1, index).T == x).to(x.dtype)[..., None]


def _neighbors(x: Tensor, c: Tensor) -> tuple[Tensor, Tensor]:
    """Position of the active box; on a border, the positions of both boxes."""
    borders = (c[:, :-1] + c[:, 1:]) / 2
    return (x[..., None] > borders).sum(-1), (x[..., None] >= borders).sum(-1)


def _boxes(x: Tensor, c: Tensor) -> Tensor:
    """Boxes with borders halfway between centers; 0.5 / 0.5 on a border."""
    k, (above, at_or_above) = c.shape[1], _neighbors(x, c)
    one_hot = torch.nn.functional.one_hot
    b = ((one_hot(above, k) + one_hot(at_or_above, k)) / 2).to(x.dtype)
    return b * (~torch.isnan(x))[..., None]


class _ActiveMFs(torch.autograd.Function):
    """
    B-splines of order 2 to 4, computed only where not zero.

    At any x, only ``order`` neighboring MFs are active. For equidistant centers,
    their position follows from a division by the center spacing, their values
    and slopes from the remainder. All other entries stay zero. Functions that would lie beyond the
    first or last center are added to the outermost one, so that it rises to 1
    and stays there.
    """

    @staticmethod
    def forward(ctx, x: Tensor, c: Tensor, order: int, uniform: bool) -> Tensor:
        index, values, slopes = _active_splines(x, c, order, uniform)
        ctx.save_for_backward(index, slopes)
        return x.new_zeros(*x.shape, c.shape[1]).scatter_add_(-1, index, values)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad: Tensor):
        index, slopes = ctx.saved_tensors
        return (grad.gather(-1, index) * slopes).sum(-1), None, None, None


def _active_splines(x: Tensor, c: Tensor, order: int,
                    uniform: bool = True) -> tuple[Tensor, Tensor, Tensor]:
    """Positions, values and slopes of the active MFs of order 2 to 4, shape (N, g, order)."""
    if not uniform:
        if order != 2:
            raise ValueError("Centers that are not equidistant require MF order 2.")
        return _active_triangles(x, c)
    k, h = c.shape[1], c[:, 1] - c[:, 0]
    # Beyond [lo, hi], everything is constant
    lo, hi = {2: (0.0, k - 1.0), 3: (-0.5, k - 0.5), 4: (-1.0, float(k))}[order]
    u = (x - c[:, 0]) / h
    missing = torch.isnan(u)
    flat = missing | (u <= lo) | (u >= hi) if order > 2 else missing | (u <= lo) | (u > hi)
    u = torch.where(missing, lo, u).clamp(lo, hi)
    if order == 3:  # pieces change halfway between the centers
        j = torch.floor(u + 0.5).clamp(0, k - 1)
    else:  # pieces change at the centers, which belong to the piece on their left
        j = (torch.ceil(u) - 1).clamp(-1 if order == 4 else 0, k - 1 if order == 4 else k - 2)
    values, slopes = _pieces(u - j, order)
    first = 0 if order == 2 else -1
    steps = torch.arange(first, first + order, device=x.device)
    if order > 2:  # exactly 1 for the outermost MF, without rounding errors
        values = torch.where(flat[..., None], (steps == 0).to(values), values)
    index = (j.long()[..., None] + steps).clamp(0, k - 1)
    slopes = slopes * (~flat)[..., None] / h[:, None]
    return index, values * (~missing)[..., None], slopes


def _active_triangles(x: Tensor, c: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """As ``_active_splines``, for triangular MFs with centers at any distance."""
    j = (torch.searchsorted(c, x.T.contiguous()) - 1).clamp(0, c.shape[1] - 2)
    left = c.gather(1, j).T
    h = c.gather(1, j + 1).T - left
    missing = torch.isnan(x)
    flat = missing | (x <= c[:, 0]) | (x > c[:, -1])
    values, slopes = _pieces(torch.where(missing, 0.0, (x - left) / h).clamp(0, 1), 2)
    index = torch.stack([j.T, j.T + 1], -1)
    return index, values * (~missing)[..., None], slopes * (~flat / h)[..., None]


def _pieces(t: Tensor, order: int) -> tuple[Tensor, Tensor]:
    """Values and slopes of the active MFs at the distance t from center j."""
    if order == 2:
        one = torch.ones_like(t)
        return torch.stack([1 - t, t], -1), torch.stack([-one, one], -1)
    if order == 3:
        a, b = 0.5 - t, 0.5 + t
        return (torch.stack([a * a / 2, 0.75 - t * t, b * b / 2], -1),
                torch.stack([-a, -2 * t, b], -1))
    s = 1 - t
    t2, s2 = t * t, s * s
    return (torch.stack([s2 * s, 4 - 3 * t2 * (2 - t), 4 - 3 * s2 * (2 - s), t2 * t], -1) / 6,
            torch.stack([-s2, t * (3 * t - 4), -s * (3 * s - 4), t2], -1) / 2)
