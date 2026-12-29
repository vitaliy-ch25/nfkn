"""Unit tests, including comparisons with the archived MATLAB code.

The reference files in tests/data were written by tests/octave/make_reference.m.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.utils.estimator_checks import parametrize_with_checks

from nfkn import NFKN, NFKNClassifier, NFKNRegressor, NFNLayer, train
from nfkn.basis import ORDERS, bspline_basis, uniform_centers
from nfkn.initialization import initialize
from nfkn.solvers import fit_linear_layer, solve_gram

F64 = torch.float64
NAN, INF = float("nan"), float("inf")


@pytest.fixture(autouse=True)
def fixed_seed():
    """The same random data in every run and on every platform."""
    torch.manual_seed(0)


def ref(name):
    path = Path(__file__).parent / "data" / f"{name}.csv"
    return torch.tensor(np.loadtxt(path, delimiter=",", ndmin=2))


def data():
    d = ref("data")
    return d[:, :2], d[:, 2:]


def assert_curve(history, name, outputs, atol):
    expected = ref(name).ravel().numpy() / np.sqrt(outputs)
    np.testing.assert_allclose(history.loss, expected, atol=atol)


# -- membership functions ------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
def test_basis_matches_matlab(order):
    r = ref(f"basis{order}")
    c = uniform_centers(torch.zeros(1, dtype=F64), torch.ones(1, dtype=F64), 5, order)
    b = bspline_basis(r[:, :1], c, order)[:, 0]
    torch.testing.assert_close(b, r[:, 1:-1], atol=1e-14, rtol=0)


def cox_de_boor(x, c, order):
    """Quadratic and cubic B-splines by recursion, as a reference.

    The outermost knots are at -inf and +inf, which preserves the partition
    of unity outside the range of the centers.
    """
    left = 2 * c[:, :1] - c[:, 1:2]
    right = 2 * c[:, -1:] - c[:, -2:-1]
    knots = torch.cat([left, c, right], 1)
    if order == 3:  # knots halfway between centers
        knots = (knots[:, :-1] + knots[:, 1:]) / 2
    # Beyond the last finite knots the MFs are constant
    x = torch.minimum(torch.maximum(x, knots[:, 0]), knots[:, -1])[..., None]

    inf = torch.full_like(left, torch.inf)
    t = torch.cat([-inf, knots, inf], 1)
    b = ((x >= t[:, :-1]) & (x < t[:, 1:])).to(x.dtype)
    for q in range(2, order + 1):
        # Rising part of function i over knots i..i+q-1; the falling part of
        # function i-1 is its complement. An infinite knot gives a constant.
        lo, hi = t[:, 1:-q], t[:, q:-1]
        rise = (x - lo) / (hi - lo)
        ones = torch.ones_like(rise[..., :1])
        rise = torch.cat([ones, rise, 0 * ones], -1)
        b = rise[..., :-1] * b[..., :-1] + (1 - rise[..., 1:]) * b[..., 1:]
    return b


@pytest.mark.parametrize("m", [2, 3, 7])
@pytest.mark.parametrize("order", [3, 4])
def test_closed_form_splines_match_the_recursion(order, m):
    lo, hi = torch.tensor([-2.0, 0.1], dtype=F64), torch.tensor([5.0, 0.3], dtype=F64)
    c = uniform_centers(lo, hi, m, order)
    x = (torch.linspace(-1.5, 2.5, 4001, dtype=F64)[:, None] * (hi - lo) + lo).requires_grad_(True)
    w = torch.randn(c.shape, dtype=F64)
    values, slopes = [], []
    for f in (bspline_basis, cox_de_boor):
        b = f(x, c, order)
        values.append(b.detach())
        slopes.append(torch.autograd.grad((b * w).sum(), x)[0])
    torch.testing.assert_close(*values, atol=1e-13, rtol=0)
    torch.testing.assert_close(*slopes, atol=1e-10, rtol=0)


@pytest.mark.parametrize("order", ORDERS)
def test_partition_of_unity_everywhere_except_nan(order):
    c = uniform_centers(torch.zeros(1, dtype=F64), torch.ones(1, dtype=F64), 4, order)
    x = torch.tensor([-INF, -1e300, -2, 0, 0.3, 1, 5, 1e300, INF, NAN], dtype=F64)[:, None]
    total = bspline_basis(x, c, order).sum(-1)[:, 0]
    torch.testing.assert_close(total, torch.tensor([1.0] * 9 + [0.0], dtype=F64))


@pytest.mark.parametrize("order", ORDERS)
def test_outermost_functions_hold_unity(order):
    c = uniform_centers(torch.zeros(1, dtype=F64), torch.ones(1, dtype=F64), 4, order)
    b = bspline_basis(torch.tensor([[-9.0], [9.0]], dtype=F64), c, order)[:, 0]
    assert b[0, 0] == 1 and b[1, -1] == 1


# -- layers ----------------------------------------------------------------------


def test_mixed_inputs_and_missing_values():
    x = torch.rand(40, 4, dtype=F64)
    x[:, 3] = torch.randint(0, 3, (40,))
    x[5, 1] = NAN
    layer = NFNLayer(4, 2, n_mfs=[3, 6, 4, None], order=[2, 4, 3, 1], synapse_order=[1, 0, 1, 0])
    layer.set_ranges(x)
    assert layer.weights_per_input == [6, 8, 12, 3]
    assert layer.n_functions == 3 + 8 + 6 + 3
    with torch.no_grad():
        layer.weight.normal_()
    parts = sum(layer.synapse(i, x[:, i]) for i in range(4))
    torch.testing.assert_close(layer(x).detach(), parts)
    assert (layer.synapse(1, x[5:6, 1]) == 0).all()


@pytest.mark.parametrize("order", ORDERS)
def test_order_one_synapse_can_represent_and_extrapolate_a_line(order):
    layer = NFNLayer(1, 1, 4, order, synapse_order=1)  # range [0, 1], spacing 1/3
    k = layer.n_functions
    with torch.no_grad():
        layer.weight[0, :k] = 3 * layer.centers[0] - 1
        layer.weight[0, k:] = 3 * (1 / 3)
    x = torch.tensor([[-1.0], [0.0], [0.37], [1.0], [4.0]], dtype=F64)
    torch.testing.assert_close(layer(x).detach(), 3 * x - 1)


@pytest.mark.parametrize("order", ORDERS)
def test_outermost_consequents_continue_outside_the_range(order):
    layer = NFNLayer(1, 1, 4, order, synapse_order=1)
    k = layer.n_functions
    with torch.no_grad():
        layer.weight.normal_()
    c, h, (w, v) = layer.centers[0], 1 / 3, layer.weight.detach()[0].split(k)
    for x, i in ((-5.0, 0), (-2.0, 0), (2.0, -1), (7.0, -1)):
        out = layer(torch.tensor([[x]], dtype=F64)).item()
        assert out == pytest.approx((w[i] + v[i] * (x - c[i]) / h).item())


def test_unknown_category_gives_zero():
    layer = NFNLayer(1, 1, None, 1)
    layer.set_ranges(torch.tensor([[1.0], [2.0], [5.0]], dtype=F64))
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, 2.0, 3.0]]))
    x = torch.tensor([[1.0], [2.0], [5.0], [3.0], [4.9], [-7.0], [NAN], [INF]], dtype=F64)
    assert layer(x).ravel().tolist() == [1, 2, 3, 0, 0, 0, 0, 0]


def class_targets(y, n_classes):
    """0/1 column for two classes, one-hot rows for three."""
    if n_classes == 2:
        return (y[:, :1] > 0).to(F64)
    codes = (y[:, 0] > 0).long() + (y[:, 0] > 0.5).long()
    return torch.nn.functional.one_hot(codes, 3).to(F64)


@pytest.mark.parametrize("activation,n_classes", [("logsig", 2), ("softmax", 3)])
def test_output_activation_is_applied_to_the_outputs_only(activation, n_classes):
    x, y = data()
    y = class_targets(y, n_classes)
    net = NFKN([2, 3, y.shape[1]], output_activation=activation)
    train(net, x, y, epochs=30)
    s = net.layers[1](net.layers[0](x)).detach()
    expected = torch.sigmoid(s) if n_classes == 2 else torch.softmax(s, 1)
    torch.testing.assert_close(net(x).detach(), expected)
    for method in ("rprop_ls", "als"):
        with pytest.raises(ValueError, match="linear outputs"):
            train(net, x, y, method=method)


@pytest.mark.parametrize("activation,outputs", [("logsig", 2), ("softmax", 1), ("softmax", 2),
                                                ("tanh", 1)])
def test_invalid_output_activation(activation, outputs):
    with pytest.raises(ValueError):
        NFKN([2, outputs], output_activation=activation)


@pytest.mark.parametrize("loss", ["sse", "cross_entropy"])
def test_two_classes_use_one_output(loss):
    X, y = load_breast_cancer(return_X_y=True)
    y = np.array(["benign", "malignant"])[y]
    model = NFKNClassifier((3,), 3, loss=loss, epochs=60).fit(X, y)
    assert model.network_.layers[-1].n_outputs == 1
    assert model.score(X, y) > 0.95
    if loss == "cross_entropy":
        p, d = model.predict_proba(X), model.decision_function(X)
        np.testing.assert_allclose(p.sum(1), 1)
        np.testing.assert_allclose(p[:, 1], 1 / (1 + np.exp(-d)))


def test_synapse_is_stretched_with_its_range():
    layer = NFNLayer(1, 1, 4, 4, synapse_order=1)
    with torch.no_grad():
        layer.weight.normal_()
    x = torch.rand(9, 1, dtype=F64)
    before = layer(x).detach()
    layer.set_ranges(torch.tensor([[-3.0], [5.0]], dtype=F64))
    torch.testing.assert_close(layer(8 * x - 3).detach(), before)


def test_state_dict_round_trip_with_categories():
    x = torch.tensor([[0.0, 1.0], [2.0, 5.0], [7.0, 3.0], [2.0, 4.0]], dtype=F64)
    settings = dict(n_mfs=[[None, 3], 3], order=[[1, 2], 4])
    net = NFKN([2, 2, 1], **settings)
    train(net, x, x[:, 1:], epochs=3)
    other = NFKN([2, 2, 1], **settings)
    other.load_state_dict(net.state_dict())
    torch.testing.assert_close(other(x), net(x))


@pytest.mark.parametrize("kwargs", [
    dict(n_mfs=1), dict(order=5), dict(order=1), dict(n_mfs=[3]), dict(synapse_order=2),
    dict(n_mfs=[None, 3]), dict(n_mfs=[[3, 3, 3], 3]),
])
def test_invalid_architecture(kwargs):
    with pytest.raises(ValueError):
        NFKN([2, 2, 1], **kwargs)


# -- least squares ----------------------------------------------------------------


def test_solve_gram_minimum_norm():
    b = torch.rand(30, 4, dtype=F64)
    b = torch.cat([b, b[:, :1]], 1)
    y = torch.rand(30, 2, dtype=F64)
    torch.testing.assert_close(solve_gram(b.T @ b, b.T @ y, 0.0), torch.linalg.pinv(b) @ y)


@pytest.mark.parametrize("synapse_order", [0, 1])
def test_centering_leaves_the_mean_unpenalized(synapse_order):
    x = torch.rand(60, 3, dtype=F64)
    y = 100 + x.sum(1, keepdim=True)
    layer = NFNLayer(3, 1, 4, 4, synapse_order)
    layer.set_ranges(x)
    fit_linear_layer(layer, layer.design(x), y, reg=1.0, center=True)
    assert abs(float((layer(x) - y).detach().mean())) < 1e-10
    fit_linear_layer(layer, layer.design(x), y, reg=1.0, center=False)
    assert abs(float((layer(x) - y).detach().mean())) > 1e-3


# -- training against MATLAB --------------------------------------------------------


def test_svd_initialization_matches_matlab():
    x, _ = data()
    net = NFKN([2, 3, 2, 2], [4, 5, 4], [2, 3, 4])
    net.layers[0].set_ranges(x)
    initialize(net, x, "svd")
    torch.testing.assert_close(net.layers[0].weight.abs().detach(), ref("rprop0_W1").abs())


@pytest.mark.parametrize("theta,relative,name", [(1e-3, False, "fkn_rmse"),
                                                 (1e-4, True, "fkn_relative_rmse")])
def test_alternating_least_squares_matches_matlab(theta, relative, name):
    x, y = data()
    net = NFKN([2, 2, 2], [[4, 5], [4, 6]])
    with torch.no_grad():  # exponential initialization of KES 2004
        net.layers[0].weight.copy_(torch.exp(
            torch.linspace(0, 1, 9, dtype=F64) * torch.tensor([[0.5], [1.0]], dtype=F64)))
    h = train(net, x, y, method="als", init=None, epochs=8, weight_reg=theta,
              relative_ridge=relative, center=False)
    assert_curve(h, name, 2, 1e-8)


@pytest.mark.parametrize("method", ["als", "rprop_ls"])
def test_pseudoinverse_is_the_limit_of_a_small_ridge(method):
    x, y = data()
    losses = [train(NFKN([2, 2, 2], 4, [4, 2]), x, y, method=method, epochs=1, **kw).loss[0]
              for kw in ({"pinv": True}, {"weight_reg": 1e-9})]
    assert losses[0] == pytest.approx(losses[1], rel=1e-3)
    with pytest.raises(ValueError, match="without a ridge"):
        train(NFKN([2, 2, 2], 4, [4, 2]), x, y, method=method, pinv=True, weight_reg=0.1)


def test_pseudoinverse_gives_the_minimum_norm_solution():
    x, y = data()
    layer = NFNLayer(2, 2, 5, 4)
    layer.set_ranges(x)
    fit_linear_layer(layer, layer.design(x), y, 0.0, pinv=True)
    w = layer.weight.detach().clone()
    fit_linear_layer(layer, layer.design(x), y, 0.0)
    torch.testing.assert_close(w, layer.weight.detach(), rtol=1e-7, atol=1e-7)


def test_svd_initialization_refuses_too_many_neurons():
    x = torch.rand(50, 2, dtype=F64)
    train(NFKN([2, 6, 1], 4, 2), x, x[:, :1], epochs=1)  # 2 inputs, 4 - 1 directions each
    with pytest.raises(ValueError, match="at most 6 neurons in hidden layer 1, got 7"):
        train(NFKN([2, 7, 1], 4, 2), x, x[:, :1])
    train(NFKN([2, 7, 1], 4, 2), x, x[:, :1], init="orthogonal", epochs=1)


def test_orthogonal_initialization():
    nets = [NFKN([3, 5, 4, 1], 4) for _ in range(3)]
    for net, seed in zip(nets, (0, 0, 1)):
        net.layers[0].set_ranges(torch.rand(20, 3, dtype=F64))
        initialize(net, torch.rand(20, 3, dtype=F64), "orthogonal", seed)
    for a, b, c in zip(*(net.layers[:-1] for net in nets)):
        torch.testing.assert_close(a.weight @ a.weight.T, torch.eye(a.n_outputs, dtype=F64))
        assert torch.equal(a.weight, b.weight)
        assert not torch.allclose(a.weight, c.weight)


@pytest.mark.parametrize("init", ["svd", "orthogonal"])
def test_evaluation_in_blocks_changes_nothing(init, monkeypatch):
    x = torch.rand(50, 3, dtype=F64)
    x[::7, 1] = torch.nan
    results = []
    for rows in (50, 8):
        monkeypatch.setattr("nfkn.network.BLOCK_ROWS", rows)
        net = NFKN([3, 5, 4, 2], 4, 4)
        net.layers[0].set_ranges(x)
        initialize(net, x, init)
        with torch.no_grad():
            results.append([net(x)] + [c for layer in net.layers for c in layer.centers])
    for a, b in zip(*results):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("order,synapse_order", [(2, 0), (3, 0), (4, 0), (2, 1), (4, 1)])
def test_linear_initialization_gives_the_sum_of_the_scaled_inputs(order, synapse_order):
    x = torch.rand(50, 2, dtype=F64)
    net = NFKN([2, 1, 1], [[4, 6], 3], order, synapse_order)
    net.layers[0].set_ranges(x)
    initialize(net, x, "linear")
    c = net.layers[0].centers
    expected = sum((x[:, i] - c[i][0]) / (c[i][-1] - c[i][0]) for i in range(2))
    torch.testing.assert_close(net.layers[0](x).detach()[:, 0], expected)


def test_linear_initialization_requires_a_single_neuron():
    x = torch.rand(50, 2, dtype=F64)
    with pytest.raises(ValueError, match="hidden layer 1 has 2"):
        train(NFKN([2, 2, 1], 4), x, x[:, :1], init="linear")
    train(NFKN([2, 2, 1, 1], 4), x, x[:, :1], init=["svd", "linear"], epochs=1)
    with pytest.raises(ValueError, match="2 values"):
        train(NFKN([2, 2, 1, 1], 4), x, x[:, :1], init=["svd"])


@pytest.mark.parametrize("n", [2, 5, 10])
def test_linear_initialization_solves_parity_in_one_step(n):
    x = (torch.arange(2**n)[:, None] >> torch.arange(n) & 1).to(F64)
    y = x.sum(1, keepdim=True) % 2
    net = NFKN([n, 1, 1], [2, n + 1])
    train(net, x, y, method="rprop_ls", init="linear", epochs=1)
    torch.testing.assert_close(net(x).detach(), y)


def test_rprop_matches_matlab_until_a_gradient_changes_sign():
    """PyTorch's Rprop skips a weight after a sign change, the MATLAB code does not."""
    x, y = data()
    net = NFKN([2, 3, 2, 2], [4, 5, 4], [2, 3, 4])
    with torch.no_grad():
        for i in (0, 1):
            net.layers[i].weight.copy_(ref(f"rprop0_W{i + 1}"))
    h = train(net, x, y, method="rprop_ls", init=None, epochs=30, weight_reg=1e-5,
              center=False)
    expected = ref("rprop_rmse").ravel().numpy()
    np.testing.assert_allclose(h.loss[:2], expected[:2], rtol=1e-3)
    assert min(h.loss) < 1.2 * expected.min()


def test_single_layer_matches_matlab():
    x, y = data()
    layer = NFNLayer(2, 2, 5, 4)
    layer.set_ranges(x)
    fit_linear_layer(layer, layer.design(x), y, 1e-5, relative=True)
    rmse = float((layer(x) - y).detach().square().mean().sqrt())
    assert rmse == pytest.approx(float(ref("single_rmse")), abs=1e-12)


# -- training -------------------------------------------------------------------------


@pytest.mark.parametrize("n_classes", [None, 2, 3])
@pytest.mark.parametrize("synapse_order", [0, 1])
@pytest.mark.parametrize("method,dropout", [("adamw", 0.0), ("adamw", 0.2), ("rprop", 0.0),
                                            ("rprop_ls", 0.0)])
def test_loss_decreases(method, dropout, synapse_order, n_classes):
    x, y = data()
    activation = None
    if n_classes:
        if method == "rprop_ls":
            pytest.skip("requires linear outputs")
        y = class_targets(y, n_classes)
        activation = "logsig" if n_classes == 2 else "softmax"
    else:
        y = (y - y.mean(0)) / y.std(0)
    net = NFKN([2, 6, 6, y.shape[1]], 4, [4, 2, 3], synapse_order, output_activation=activation)
    h = train(net, x, y, method=method, dropout=dropout, epochs=100, batch_size=32)
    assert min(h.loss) < 0.8 * h.loss[0]
    assert np.isfinite(h.loss).all()


@pytest.mark.parametrize("synapse_order", [0, 1])
@pytest.mark.parametrize("order", [2, 3, 4])
def test_mf_ranges_replace_batch_normalization(order, synapse_order):
    """MFs on mean +- 2 sigma equal normalization followed by MFs on +-2."""
    layer = NFNLayer(3, 2, 5, order, synapse_order)
    with torch.no_grad():
        layer.weight.normal_()
    z = 3 * torch.randn(100, 3, dtype=F64) + 7
    mean, sigma = z.mean(0), z.std(0)
    layer.set_ranges(torch.stack([mean - 2 * sigma, mean + 2 * sigma]))
    actual = layer(z).detach()
    layer.set_ranges(torch.tensor([[-2.0], [2.0]], dtype=F64).expand(2, 3))
    torch.testing.assert_close(layer((z - mean) / sigma).detach(), actual)


def test_adamw_keeps_the_final_or_the_best_validated_state():
    x, y = data()
    y = (y - y.mean(0)) / y.std(0)
    h = train(NFKN([2, 5, 2]), x, y, epochs=30)
    assert h.best_epoch == 29
    net = NFKN([2, 5, 2])
    h = train(net, x[::2], y[::2], epochs=60, lr=0.3, x_val=x[1::2], y_val=y[1::2])
    assert h.best_epoch == int(np.argmin(h.val_loss))
    rmse = float((net(x[1::2]) - y[1::2]).detach().square().mean().sqrt())
    assert rmse == pytest.approx(min(h.val_loss))


@pytest.mark.parametrize("rows,batch_size", [(257, 256), (5, 2), (3, 256), (2, 2)])
def test_batches_with_a_single_row_are_left_out(rows, batch_size):
    x = torch.rand(rows, 2, dtype=F64)
    h = train(NFKN([2, 2, 1], 3), x, x[:, :1], epochs=2, batch_size=batch_size,
              init="orthogonal")
    assert np.isfinite(h.loss).all()


def test_missing_values_in_training():
    x, y = data()
    x = x.clone()
    x[::7, 0] = NAN
    for method in ("adamw", "rprop", "rprop_ls", "als"):
        net = NFKN([2, 2, 2], 4, [4, 2])
        train(net, x, y, method=method, epochs=5)
        assert torch.isfinite(net(x)).all()


def test_als_rescales_and_accepts_cubic_hidden_mfs_and_order_one_synapses():
    x, y = data()
    net = NFKN([2, 3, 2], [4, 6], [4, 2], [1, 0])
    h = train(net, x, y, method="als", epochs=30, weight_reg=1e-4)
    assert min(h.loss) < 0.5 * h.loss[0]
    out = net.layers[0](x).detach()
    torch.testing.assert_close(out.amin(0), torch.zeros(3, dtype=F64), atol=1e-9, rtol=0)
    torch.testing.assert_close(out.amax(0), torch.ones(3, dtype=F64), atol=1e-9, rtol=0)


@pytest.mark.parametrize("net,kwargs", [
    (([2, 2, 2],), dict(method="ngd")),
    (([2, 2, 2], 4, 4), dict(method="als")),
    (([2, 2, 2], 4, 2, 1), dict(method="als")),
    (([2, 2],), dict(method="als")),
    (([2, 2, 2, 2],), dict(method="als")),
    (([2, 2, 2],), dict(method="rprop", dropout=0.1)),
    (([2, 2, 2],), dict(dropout=1.0)),
    (([2, 2, 2],), dict(weight_reg=[0.1])),
    (([2, 2, 2],), dict(weight_reg=-1.0)),
    (([2, 2, 2],), dict(init="exponential")),
    (([2, 2, 2],), dict(relative_ridge=True)),
    (([2, 2, 2],), dict(method="rprop", relative_ridge=True)),
])
def test_invalid_training_options(net, kwargs):
    with pytest.raises(ValueError):
        train(NFKN(*net), *data(), **kwargs)


def test_training_is_deterministic():
    x, y = data()
    nets = [NFKN([2, 3, 2], 4, 3) for _ in range(2)]
    for net in nets:
        train(net, x, y, epochs=20, dropout=0.1, batch_size=50)
    assert torch.equal(nets[0](x), nets[1](x))


def test_adamw_with_one_batch_does_not_depend_on_the_seed():
    x, y = data()
    nets = [NFKN([2, 3, 2], 4, 3) for _ in range(2)]
    for seed, net in enumerate(nets):
        train(net, x, y, epochs=20, batch_size=len(x), seed=seed)
    assert torch.equal(nets[0](x), nets[1](x))


# -- estimators -------------------------------------------------------------------------


@parametrize_with_checks([
    NFKNRegressor((4,), 3, epochs=40),
    NFKNRegressor((2,), 3, method="rprop_ls", epochs=20),
    NFKNRegressor((), 4, 4, method="rprop_ls"),
    NFKNRegressor((2,), 3, 2, method="als", epochs=5),
    NFKNClassifier((4, 4), epochs=40),
    NFKNClassifier((2,), 3, method="rprop", epochs=60),
    NFKNClassifier((2,), 3, method="rprop_ls", epochs=20),
])
def test_scikit_learn_compatibility(estimator, check):
    check(estimator)


def test_classifier_losses_and_missing_values():
    X, y = load_iris(return_X_y=True)
    X[::10, 2] = np.nan
    for loss in ("sse", "cross_entropy"):
        model = NFKNClassifier((3,), 3, 3, loss=loss, epochs=100, early_stopping=True,
                               random_state=0).fit(X, y)
        assert model.score(X, y) > 0.93
        assert hasattr(model, "predict_proba") == (loss == "cross_entropy")


def test_categorical_feature():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.integers(0, 24, 600), rng.random(600)])
    y = rng.normal(size=24)[X[:, 0].astype(int)] + X[:, 1]
    model = NFKNRegressor((), 4, categorical_features=[0], method="rprop_ls").fit(X, y)
    assert model.score(X, y) > 0.999
    assert clone(model).get_params() == model.get_params()


@pytest.mark.parametrize("synapse_order", [0, 1])
@pytest.mark.parametrize("order", [2, 3, 4])
def test_scale_of_hidden_weights_does_not_matter(order, synapse_order):
    """The MFs follow the hidden outputs, so scaling the hidden weights changes nothing."""
    x = torch.rand(200, 3, dtype=F64)
    net = NFKN([3, 4, 1], 5, order, synapse_order)
    outs = []
    with torch.no_grad():
        for layer in net.layers:
            layer.weight.normal_()
        net.layers[0].set_ranges(x)
        for scale in (1.0, 0.01):
            net.layers[0].weight *= scale
            net.layers[1].set_ranges(net.layers[0](x))
            outs.append(net(x))
    torch.testing.assert_close(*outs)


def test_weight_reg_per_layer():
    x = torch.rand(300, 3, dtype=F64)
    y = torch.sin(6 * x[:, :1]) * x[:, 1:2] + x[:, 2:]  # cannot be fitted exactly
    size = {}
    # One epoch of ALS fits the output layer only, so that the ridge must shrink it.
    # Over more epochs, rounding decides which of many similar solutions is kept
    for method, epochs in (("adamw", 20), ("als", 1)):
        for reg in (0.0, (0.0, 1.0), (1.0, 0.0)):
            net = NFKN([3, 3, 1], 4, 2)
            train(net, x, y, method=method, epochs=epochs, weight_reg=reg)
            size[method, reg] = [float(layer.weight.detach().norm()) for layer in net.layers]
        assert size[method, (0.0, 1.0)][1] < size[method, 0.0][1]
    assert size["adamw", (1.0, 0.0)][0] < size["adamw", 0.0][0]


def test_layers_trained_by_rprop_are_not_regularized():
    x, y = data()
    curves = [train(NFKN([2, 3, 2]), x, y, method="rprop_ls", epochs=5, weight_reg=reg).loss
              for reg in (0.1, [0.0, 0.1])]
    assert curves[0] == curves[1]
    for method, reg in (("rprop", 0.1), ("rprop", [0.0, 0.1]), ("rprop_ls", [0.1, 0.1])):
        with pytest.raises(ValueError, match="regularized"):
            train(NFKN([2, 3, 2]), x, y, method=method, weight_reg=reg)
