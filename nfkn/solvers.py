"""
nfkn.solvers: Least Squares

Regularized least squares for parameters that enter linearly.

Functions:
----------
- solve_gram       : Solve the normal equations for a given Gram matrix
- solve_pinv       : Solve by the pseudoinverse of the matrix itself
- fit_linear_layer : Fit the weights of one layer to given targets
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def solve_gram(gram: Tensor, rhs: Tensor, reg: float, relative: bool = False) -> Tensor:
    """
    Solve (gram + r I) W = rhs for a symmetric positive semidefinite gram.

    ``r = reg``, or ``reg`` times the largest eigenvalue if ``relative``.
    Cholesky factorization uses the symmetry. If the matrix is numerically
    singular, e.g. for reg = 0, the minimum-norm solution is returned.
    """
    if relative:
        reg = reg * torch.linalg.matrix_norm(gram, 2)
    a = gram + reg * torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
    factor, info = torch.linalg.cholesky_ex(a)
    if info == 0:
        diag = factor.diagonal()
        # A tiny pivot means rank deficiency hidden by rounding
        if diag.min() > 1e-7 * diag.max():
            return torch.cholesky_solve(rhs, factor)
    return torch.linalg.pinv(a, hermitian=True) @ rhs


def solve_pinv(a: Tensor, rhs: Tensor) -> Tensor:
    """
    Minimum-norm least-squares solution of a W = rhs by numpy.linalg.pinv.

    Singular values are neglected below the tolerance that MATLAB uses.
    """
    a_np = a.detach().cpu().numpy()
    tolerance = max(a_np.shape) * np.finfo(a_np.dtype).eps
    return torch.as_tensor(np.linalg.pinv(a_np, rcond=tolerance)).to(a) @ rhs


def fit_linear_layer(layer, b: Tensor, y: Tensor, reg: float, *, relative: bool = False,
                     center: bool = False, pinv: bool = False) -> None:
    """
    Fit the weights of an :class:`~nfkn.NFNLayer` to targets y.

    ``reg = 0`` gives the minimum-norm solution.

    With ``center``, the MF columns and the targets are centered first. The
    mean of the targets is then not shrunk by the penalty, and the
    constant direction shared by all inputs no longer dominates the matrix.
    The network needs no bias for this: the offset is distributed over the
    inputs, which is exact because the MFs of each input sum to 1. This does
    not hold for rows with missing values, so centering is skipped for them.

    Parameters
    ----------
        layer : NFNLayer
            Its weights are overwritten.
        b : Tensor
            Design matrix of the layer, one row per sample.
        y : Tensor
            Targets, one column per output.
        reg : float
            Ridge parameter theta.
        relative : bool
            Multiply theta by the largest eigenvalue of the matrix.
        center : bool
            Center the columns and the targets as described above.
        pinv : bool
            Use numpy.linalg.pinv; requires ``reg = 0``.
    """
    if pinv and reg > 0:
        raise ValueError("The pseudoinverse has no ridge parameter; set weight_reg to 0.")
    if center and torch.allclose(b[:, layer._constant].sum(1),
                                 b.new_tensor(float(layer.n_inputs))):
        b_mean, y_mean = b.mean(0), y.mean(0)
        b, y = b - b_mean, y - y_mean
    else:
        center = False
    if pinv:
        w = solve_pinv(b, y).T
    elif reg > 0:
        w = solve_gram(b.T @ b, b.T @ y, reg, relative).T
    else:  # not via the Gram matrix, which squares the condition number
        q, r = torch.linalg.qr(b)
        w = (torch.linalg.pinv(r) @ (q.T @ y)).T
    with torch.no_grad():
        layer.weight.copy_(w)
    if center:
        layer.add_offset(y_mean - w @ b_mean)
