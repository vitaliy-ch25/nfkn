"""
Solve the N-parity problem with a single hidden neuron and 3N + 1 weights in
one least-squares step.
"""

import torch
from nfkn import NFKN, train

for n in (2, 5, 10, 15):
    # All 2^N combinations of N bits, target: 1 if the number of ones is odd
    x = (torch.arange(2**n)[:, None] >> torch.arange(n) & 1).double()
    y = x.sum(1, keepdim=True) % 2

    # The hidden neuron starts as the sum of the bits, which takes the values
    # 0 to N; the output synapse has one triangular MF at each of them
    net = NFKN([n, 1, 1], n_mfs=[2, n + 1], order=2)
    train(net, x, y, method="rprop_ls", init="linear", epochs=1)

    errors = int(((net(x) > 0.5) != (y > 0.5)).sum())
    n_weights = sum(p.numel() for p in net.parameters())
    print(f"N = {n:2d}: {n_weights} weights, {errors} errors for {len(x)} patterns")
