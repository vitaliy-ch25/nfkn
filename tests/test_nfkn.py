"""Unit tests, including comparisons with the archived MATLAB code.

The reference files in tests/data were written by tests/octave/make_reference.m.
"""

import pickle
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
    layer = NFNLayer(4, 2, n_mfs=[3, 6, 4, None], order=[2, 4, 3, 1])
    layer.set_ranges(x)
    assert layer.weights_per_input == [3, 8, 6, 3]
    assert layer.n_functions == 3 + 8 + 6 + 3
    with torch.no_grad():
        layer.weight.normal_()
    parts = sum(layer.synapse(i, x[:, i]) for i in range(4))
    torch.testing.assert_close(layer(x).detach(), parts)
    assert (layer.synapse(1, x[5:6, 1]) == 0).all()


def test_rule_for_unknown_values_is_zero_in_a_new_layer():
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
    layer = NFNLayer(1, 1, 4, 4)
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
    dict(n_mfs=1), dict(order=5), dict(order=1), dict(n_mfs=[3]),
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


def test_centering_leaves_the_mean_unpenalized():
    x = torch.rand(60, 3, dtype=F64)
    y = 100 + x.sum(1, keepdim=True)
    layer = NFNLayer(3, 1, 4, 4)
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


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_autosize_reduces_the_layers_one_after_the_other(dtype, capsys):
    x = torch.rand(500, 2, dtype=dtype)
    net = NFKN([2, 64, 20, 300, 1], 5, [2, 4, 4, 4], dtype=dtype)
    train(net, x, x[:, :1], epochs=1, autosize=True, verbose=True)
    assert [layer.n_outputs for layer in net.layers] == [8, 20, 120, 1]  # 2 * 4, limit, 20 * 6
    assert "from [64, 20, 300] to [8, 20, 120] neurons" in capsys.readouterr().err
    assert net.layers[1].weight.shape == (20, 8 * 7)
    assert net.layers[1].unknown.shape == (20, 8)
    assert net(x).dtype == dtype


def test_autosize_gives_the_same_network_as_the_right_sizes():
    x, y = data()
    a, b = NFKN([2, 50, 5, 2], 4, 2), NFKN([2, 6, 5, 2], 4, 2)
    for net in (a, b):
        train(net, x, y, epochs=3, autosize=net is a)
    assert torch.equal(a(x), b(x))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_autosize_ignores_rounding_errors(dtype):
    a = torch.rand(50, 1, dtype=F64) * 7 + 3
    x = torch.cat([a, 0.37 * a + 1.1], 1).to(dtype)  # the second input adds nothing
    net = NFKN([2, 64, 1], 5, 4, dtype=dtype)
    train(net, x, x[:, :1], epochs=1, autosize=True)
    assert net.layers[0].n_outputs == 6


def test_autosize_requires_svd():
    x = torch.rand(50, 2, dtype=F64)
    for init in ("orthogonal", None):
        with pytest.raises(ValueError, match="autosize"):
            train(NFKN([2, 7, 1], 4, 2), x, x[:, :1], init=init, autosize=True)
    net = NFKN([2, 9, 50, 1], 4, 2)
    train(net, x, x[:, :1], init=["orthogonal", "svd"], autosize=True, epochs=1)
    assert [layer.n_outputs for layer in net.layers] == [9, 24, 1]  # 9 * 3 - 3 dependent


def test_autosize_in_the_estimators():
    rng = np.random.default_rng(0)
    X = rng.random((200, 2))
    X[::9, 0] = np.nan
    y = (X[:, 1] > 0.5).astype(int)
    model = NFKNClassifier((40, 3), order=2, epochs=3, autosize=True, random_state=0).fit(X, y)
    assert model.hidden_layer_sizes == (40, 3)
    assert model.hidden_layer_sizes_[1] == 3 and model.hidden_layer_sizes_[0] < 40
    copy = pickle.loads(pickle.dumps(model))
    assert np.array_equal(copy.predict_proba(X), model.predict_proba(X))
    with pytest.raises(ValueError, match="autosize=True"):
        NFKNClassifier((40, 3), order=2).fit(X, y)
    plain = NFKNClassifier((4,), epochs=1).fit(X, y)
    assert plain.hidden_layer_sizes_ == (4,)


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
        monkeypatch.setattr("nfkn.initialization.BLOCK_ROWS", rows)
        net = NFKN([3, 5, 4, 2], 4, 4)
        net.layers[0].set_ranges(x)
        initialize(net, x, init)
        with torch.no_grad():
            results.append([net(x)] + [c for layer in net.layers for c in layer.centers])
    for a, b in zip(*results):
        torch.testing.assert_close(a, b)


def test_active_mfs_give_the_design_matrix():
    x = torch.rand(60, 5, dtype=F64) * 3
    x[:, 3] = torch.randint(0, 4, (60,))
    x[:, 4] = torch.randint(0, 7, (60,))
    layer = NFNLayer(5, 2, [4, 5, 3, 6, None], [4, 2, 3, 1, 1])
    layer.set_ranges(x)
    # Beyond the range, on the borders, missing and unknown
    x = torch.cat([x, x[:6] - 5, x[:6] + 50, torch.full((1, 5), NAN), layer_points(layer)])
    index, values = layer.active(x)
    dense = x.new_zeros(len(x), layer.n_weights).scatter_add_(1, index, values)
    assert values.shape[1] == 4 + 2 + 3 + 2 + 1
    assert torch.equal(dense, layer.design(x))


def test_free_centers():
    x = torch.rand(200, 3, dtype=F64)
    layer = NFNLayer(3, 2, [5, 4, 5], [2, 3, 2])
    layer.set_ranges(x)
    layer.weight.data = torch.rand_like(layer.weight)
    x = torch.cat([x, x[:5] - 2, x[:5] + 2, torch.full((1, 3), NAN), layer_points(layer)])
    before = layer.design(x)
    layer.set_centers(0, layer.centers[0])  # same centers, now searched
    torch.testing.assert_close(layer.design(x), before, rtol=0, atol=1e-12)
    centers = np.array([0.0, 0.1, 0.15, 0.7, 1.0])
    layer.set_centers(0, centers)
    column = x[:, 0].numpy()
    hats = np.stack([np.interp(column, centers, e) for e in np.eye(5)], 1)
    hats[np.isnan(column)] = 0
    np.testing.assert_allclose(layer.design(x)[:, :5], hats, atol=1e-12)
    torch.testing.assert_close(layer.design(x)[:, 5:], before[:, 5:], rtol=0, atol=0)
    index, values = layer.active(x)
    dense = x.new_zeros(len(x), layer.n_weights).scatter_add_(1, index, values)
    assert torch.equal(dense, layer.design(x))
    inner = (torch.rand(20, 3, dtype=F64) * 0.9 + 0.05).requires_grad_(True)
    assert torch.autograd.gradcheck(layer, inner)
    np.testing.assert_allclose(layer.synapse(0, x[:200, 0]).detach(),
                               hats[:200] @ layer.weight.detach().numpy()[:, :5].T, atol=1e-12)
    # Saved and restored, and reset by set_ranges
    other = NFNLayer(3, 2, [5, 4, 5], [2, 3, 2])
    other.load_state_dict(layer.state_dict())
    assert torch.equal(other.design(x), layer.design(x))
    layer.set_ranges(x[:200])
    assert all(layer.uniform)
    for i, wrong in ((1, layer.centers[1]), (0, centers[:4]), (0, centers[::-1].copy())):
        with pytest.raises(ValueError):
            layer.set_centers(i, wrong)


@pytest.mark.parametrize("input_range", ["minmax", "sigma"])
@pytest.mark.parametrize("method", ["adamw", "lbfgs", "rprop", "rprop_ls", "als"])
def test_training_keeps_free_input_centers(method, input_range):
    x = torch.rand(120, 2, dtype=F64) ** 4
    y = torch.sqrt(x[:, :1]) + x[:, 1:]
    y = (y - y.mean()) / y.std()
    centers = torch.tensor([0, 0.01, 0.05, 0.2, 1], dtype=F64)
    net = NFKN([2, 3, 1], 5, 2)
    net.layers[0].set_centers(0, centers)
    net.layers[1].set_centers(0, centers)  # replaced by the training
    train(net, x, y, method=method, epochs=5, input_range=input_range)
    first, last = net.layers
    assert torch.equal(first.centers[0], centers) and first.uniform == [False, True]
    assert not torch.equal(first.centers[1], NFKN([2, 3, 1], 5, 2).layers[0].centers[1])
    assert all(last.uniform)


@pytest.mark.parametrize("order, default", [(2, 2.5), (3, 3.0), (4, 3.0)])
@pytest.mark.parametrize("method", ["adamw", "lbfgs"])
def test_n_sigmas(method, order, default):
    torch.manual_seed(0)
    x = torch.randn(300, 2, dtype=F64)
    y = x[:, :1] * x[:, 1:]

    def trained(n_sigmas, **kwargs):
        net = NFKN([2, 3, 1], 5, order)
        train(net, x, y, method=method, epochs=3, batch_size=300, n_sigmas=n_sigmas, **kwargs)
        return net

    usual, same = trained(None), trained(default)
    assert torch.allclose(usual(x), same(x), rtol=1e-12)
    net = trained([1.5, 2.0], input_range="sigma")
    hidden = net.layers[0](x).detach()
    for layer, values, number in zip(net.layers, (x, hidden), (1.5, 2.0)):
        mean, sigma = values.mean(0), values.std(0, unbiased=False)
        for i in range(layer.n_inputs):
            low, high = layer.centers[i][[0, -1]].tolist()
            assert low == pytest.approx(float(mean[i] - number * sigma[i]), abs=1e-4)
            assert high == pytest.approx(float(mean[i] + number * sigma[i]), abs=1e-4)
    assert not torch.allclose(usual(x), net(x))


def test_n_sigmas_is_checked():
    x = torch.rand(50, 2, dtype=F64)
    y = x[:, :1]
    for bad, kwargs in [
        (0, {}), ([2.0], {}), (float("inf"), {}),
        (2.0, dict(method="rprop_ls")),  # no sigma rule anywhere
        ([2.0, None], {}),  # inputs by minimum and maximum
        ([2.0, 2.0], dict(method="rprop_ls", input_range="sigma")),
    ]:
        with pytest.raises(ValueError, match="n_sigmas"):
            train(NFKN([2, 2, 1]), x, y, epochs=1, n_sigmas=bad, **kwargs)
    train(NFKN([2, 2, 1]), x, y, epochs=1, method="rprop_ls", input_range="sigma", n_sigmas=2.0)
    NFKNRegressor((2,), epochs=1, n_sigmas=[None, 2.0]).fit(x.numpy(), y[:, 0].numpy())


def layer_points(layer):
    """Rows that lie on a center or halfway between two centers of each input."""
    rows = [[(c[j % len(c)] + c[(j + k) % len(c)]) / 2 for c in layer.centers]
            for j in range(7) for k in (0, 1)]
    return torch.tensor(rows, dtype=F64)


@pytest.mark.parametrize("sizes", [[3, 1], [3, 4, 1], [3, 4, 4, 1]])
@pytest.mark.parametrize("method", ["adamw", "lbfgs", "rprop", "rprop_ls", "als"])
def test_training_with_many_rows_in_blocks_changes_nothing(method, sizes, monkeypatch):
    if method == "als" and len(sizes) != 3:
        pytest.skip("two layers only")
    x = torch.rand(100, 3, dtype=F64)
    x[:, 2] = torch.randint(0, 4, (100,))
    x[::9, 1] = NAN
    y = torch.sin(6 * x[:, :1]) + x[:, 2:] / 4
    results = []
    for block in (20000, 30):
        monkeypatch.setattr("nfkn.training.BLOCK_ROWS", block)
        net = NFKN(sizes, [[5, 4, None]] + [5] * (len(sizes) - 2),
                   [[4, 2, 1]] + [2] * (len(sizes) - 2))
        history = train(net, x, y, method=method, epochs=5, batch_size=40,
                        weight_reg=0.0 if method == "rprop" else 1e-3)
        results.append((history.loss, net(x).detach()))
    np.testing.assert_allclose(results[0][0], results[1][0], rtol=1e-8)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=1e-7)


@pytest.mark.parametrize("order", [2, 3, 4])
def test_linear_initialization_gives_the_sum_of_the_scaled_inputs(order):
    x = torch.rand(50, 2, dtype=F64)
    net = NFKN([2, 1, 1], [[4, 6], 3], order)
    net.layers[0].set_ranges(x)
    initialize(net, x, "linear")
    c = net.layers[0].centers
    expected = sum((x[:, i] - c[i][0]) / (c[i][-1] - c[i][0]) for i in range(2))
    torch.testing.assert_close(net.layers[0](x).detach()[:, 0], expected)


@pytest.mark.parametrize("order", [2, 3, 4])
@pytest.mark.parametrize("neurons", [2, 3, 5])
def test_linear_initialization_of_several_neurons_is_an_orthogonal_map(neurons, order):
    x = 7 * torch.rand(50, 3, dtype=F64)
    net = NFKN([3, neurons, 1], 4, order)
    net.layers[0].set_ranges(x)
    initialize(net, x, "linear", seed=1)
    z = 2 * (x - x.amin(0)) / (x.amax(0) - x.amin(0)) - 1
    if order > 2:  # the line continues to the marginal MFs
        z = z * 3 / 5
    slopes = torch.linalg.lstsq(z, net.layers[0](x).detach()).solution.T
    torch.testing.assert_close(net.layers[0](x).detach(), z @ slopes.T)
    n = min(neurons, 3)
    gram = slopes @ slopes.T if neurons <= 3 else slopes.T @ slopes
    torch.testing.assert_close(gram, torch.eye(n, dtype=F64))


def test_linear_initialization_needs_several_inputs_for_several_neurons():
    x = torch.rand(50, 2, dtype=F64)
    with pytest.raises(ValueError, match="hidden layer 1 gives 3 neurons"):
        train(NFKN([1, 3, 1], 4), x[:, :1], x[:, :1], init="linear")
    with pytest.raises(ValueError, match="2 values"):
        train(NFKN([2, 2, 1, 1], 4), x, x[:, :1], init=["svd"])


def test_automatic_initialization_is_linear_for_a_single_neuron_and_svd_otherwise():
    x = torch.rand(50, 2, dtype=F64)
    nets = []
    for init in ("auto", ["svd", "linear"]):
        net = NFKN([2, 2, 1, 1], 4)
        net.layers[0].set_ranges(x)
        initialize(net, x, init)
        nets.append(net)
    torch.testing.assert_close(nets[0].layers[0].weight, nets[1].layers[0].weight)
    torch.testing.assert_close(nets[0].layers[1].weight, nets[1].layers[1].weight)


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
@pytest.mark.parametrize("method,dropout", [("adamw", 0.0), ("adamw", 0.2), ("lbfgs", 0.0),
                                            ("rprop", 0.0),
                                            ("rprop_ls", 0.0)])
def test_loss_decreases(method, dropout, n_classes):
    x, y = data()
    activation = None
    if n_classes:
        if method == "rprop_ls":
            pytest.skip("requires linear outputs")
        y = class_targets(y, n_classes)
        activation = "logsig" if n_classes == 2 else "softmax"
    else:
        y = (y - y.mean(0)) / y.std(0)
    net = NFKN([2, 6, 6, y.shape[1]], 4, [4, 2, 3], output_activation=activation)
    h = train(net, x, y, method=method, dropout=dropout, epochs=100, batch_size=32)
    assert min(h.loss) < 0.8 * h.loss[0]
    assert np.isfinite(h.loss).all()


@pytest.mark.parametrize("order", [2, 3, 4])
def test_mf_ranges_replace_batch_normalization(order):
    """MFs on mean +- 2 sigma equal normalization followed by MFs on +-2."""
    layer = NFNLayer(3, 2, 5, order)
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


@pytest.mark.parametrize("order,m,half", [(4, 3, 1.5), (4, 5, 2.0), (3, 7, 2.25), (4, 9, 2.4),
                                          (2, 5, 2.5), (2, 9, 2.5)])
@pytest.mark.parametrize("method", ["adamw", "lbfgs"])
def test_hidden_mfs_are_placed_by_the_exact_statistics_of_a_full_batch(method, order, m, half):
    """Marginal MFs at 3 standard deviations, outermost triangular MFs at 2.5."""
    x, y = data()
    net = NFKN([2, 3, 2, 2], [4, m, m], [4, order, order])
    train(net, x, (y - y.mean(0)) / y.std(0), method=method, epochs=5, batch_size=len(x),
          init="orthogonal")
    z = x
    for this, following in zip(net.layers[:-1], net.layers[1:]):
        z = this(z).detach()
        mean, sigma = z.mean(0), torch.sqrt(z.var(0, unbiased=False) + 1e-5)
        inner = 1 if order > 2 else 0
        for i, c in enumerate(following.centers):
            assert float(c[inner]) == pytest.approx(float(mean[i] - half * sigma[i]))
            assert float(c[-1 - inner]) == pytest.approx(float(mean[i] + half * sigma[i]))
            if order > 2:
                assert float(c[-1]) == pytest.approx(float(mean[i] + 3 * sigma[i]))


@pytest.mark.parametrize("order,m,half", [(4, 3, 1.5), (3, 5, 2.0), (2, 4, 2.5)])
def test_sigma_range_of_the_inputs_ignores_outliers_but_stays_within_the_data(order, m, half):
    x = torch.randn(1000, 3, dtype=F64)
    x[0, 0], x[1, 1] = 100.0, NAN
    x[:, 2] = torch.arange(1000) % 4
    net = NFKN([3, 1], [[m, m, None]], [[order, order, 1]])
    train(net, x, x[:, :1].clone(), method="rprop_ls", input_range="sigma")
    c = net.layers[0].centers
    inner = 1 if order > 2 else 0
    for i in range(2):
        v = x[~torch.isnan(x[:, i]), i]
        mean, sigma = v.mean(), v.std(unbiased=False)
        assert float(c[i][inner]) == pytest.approx(max(float(v.min()), float(mean - half * sigma)))
        assert float(c[i][-1 - inner]) == pytest.approx(
            min(float(v.max()), float(mean + half * sigma)))
    assert c[2].tolist() == [0, 1, 2, 3]


def test_sigma_range_requires_overlapping_mfs():
    x, y = data()
    with pytest.raises(ValueError, match="order 2"):
        train(NFKN([2, 2], 4, 1), x, y, method="rprop_ls", input_range="sigma")
    with pytest.raises(ValueError, match="input_range"):
        train(NFKN([2, 2]), x, y, input_range="quantile")


@pytest.mark.parametrize("n_classes", [None, 2, 3])
def test_lbfgs_reports_the_loss_of_the_trained_network(n_classes):
    x, y = data()
    if n_classes:
        y = class_targets(y, n_classes)
    activation = {None: None, 2: "logsig", 3: "softmax"}[n_classes]
    net = NFKN([2, 4, y.shape[1]], output_activation=activation)
    h = train(net, x, y, method="lbfgs", epochs=20, weight_reg=0.01)
    out = net.linear_output(x).detach()
    if n_classes is None:
        loss = float((out - y).square().mean().sqrt())
    elif n_classes == 2:
        loss = float(torch.nn.functional.binary_cross_entropy_with_logits(out, y))
    else:
        loss = float(torch.nn.functional.cross_entropy(out, y))
    assert h.loss[-1] == pytest.approx(loss)
    assert h.best_epoch == len(h.loss) - 1


@pytest.mark.parametrize("theta", [1e-3, 1.0])
def test_lbfgs_finds_the_ridge_solution_of_a_single_layer(theta):
    x, y = data()
    net, exact = NFKN([2, 2], 4), NFKN([2, 2], 4)
    train(net, x, y, method="lbfgs", epochs=500, weight_reg=theta)
    train(exact, x, y, method="rprop_ls", weight_reg=theta, center=False)
    torch.testing.assert_close(net(x).detach(), exact(x).detach(), atol=1e-6, rtol=0)


def test_lbfgs_with_a_ridge_on_all_layers_keeps_the_hidden_outputs_usable():
    """The ridge must not shrink them to the size of the constant in the normalization."""
    x, y = data()
    net = NFKN([2, 4, 4, 2])
    h = train(net, x, (y - y.mean(0)) / y.std(0), method="lbfgs", epochs=200, weight_reg=1e-3)
    z = x
    for layer in net.layers[:-1]:
        z = layer(z).detach()
        assert float(z.var(0).min()) > 1e-3
    assert h.loss[-1] < 0.5 * h.loss[0]


def test_lbfgs_stops_when_it_makes_no_progress_and_accepts_validation_data():
    x, y = data()
    h = train(NFKN([2, 2], 4), x, y, method="lbfgs", epochs=5000)
    assert len(h.loss) < 5000
    h = train(NFKN([2, 5, 2]), x[::2], y[::2], method="lbfgs", epochs=60, x_val=x[1::2],
              y_val=y[1::2])
    assert h.best_epoch == int(np.argmin(h.val_loss))


def test_missing_values_in_training():
    x, y = data()
    x = x.clone()
    x[::7, 0] = NAN
    for method in ("adamw", "lbfgs", "rprop", "rprop_ls", "als"):
        net = NFKN([2, 2, 2], 4, [4, 2])
        train(net, x, y, method=method, epochs=5)
        assert torch.isfinite(net(x)).all()


@pytest.mark.parametrize("method", ["adamw", "lbfgs", "rprop", "rprop_ls", "als"])
def test_rules_for_unknown_inputs(method):
    """Zero if learned with missing values in training, otherwise the mean of the synapse."""
    x, y = data()
    x = torch.cat([x, (torch.arange(len(x)) % 3)[:, None].to(F64)], 1)
    x[::7, 0] = NAN
    net = NFKN([3, 2, 2], [[4, 4, None], 4], [[4, 4, 1], 2])
    train(net, x, y, method=method, epochs=5, x_val=x, y_val=y)
    layer = net.layers[0]
    assert (layer.unknown[:, 0] == 0).all()
    for i, value in ((1, NAN), (2, NAN), (2, 7.0)):
        mean = layer.synapse(i, x[:, i]).detach().mean(0)
        torch.testing.assert_close(layer.unknown[:, i], mean)
        torch.testing.assert_close(layer.synapse(i, torch.tensor([value], dtype=F64))[0], mean)
    row = torch.tensor([[NAN, NAN, 7.0]], dtype=F64)
    torch.testing.assert_close(layer(row).detach()[0], layer.unknown.sum(1))


def test_state_dict_of_version_01_has_no_rules_for_unknown_inputs():
    net, x = NFKN([2, 3, 1]), torch.rand(20, 2, dtype=F64)
    train(net, x, x[:, :1], epochs=2)
    old = {k: v for k, v in net.state_dict().items() if "unknown" not in k}
    other = NFKN([2, 3, 1])
    other.load_state_dict(old)
    torch.testing.assert_close(other(x), net(x))
    assert (other.layers[0].unknown == 0).all()


def test_als_rescales_and_accepts_cubic_hidden_mfs():
    x, y = data()
    net = NFKN([2, 3, 2], [4, 6], [4, 2])
    h = train(net, x, y, method="als", epochs=30, weight_reg=1e-4)
    assert min(h.loss) < 0.5 * h.loss[0]
    out = net.layers[0](x).detach()
    torch.testing.assert_close(out.amin(0), torch.zeros(3, dtype=F64), atol=1e-9, rtol=0)
    torch.testing.assert_close(out.amax(0), torch.ones(3, dtype=F64), atol=1e-9, rtol=0)


@pytest.mark.parametrize("net,kwargs", [
    (([2, 2, 2],), dict(method="ngd")),
    (([2, 2, 2], 4, 4), dict(method="als")),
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


@pytest.mark.parametrize("estimator", [NFKNRegressor, NFKNClassifier])
def test_constructor_keeps_all_parameters(estimator):
    parameters = {name: object() for name in estimator().get_params()}
    assert estimator(**parameters).get_params(deep=False) == parameters


@pytest.mark.parametrize("method", ["adamw", "lbfgs", "rprop"])
def test_progress(method, capsys):
    x, y = load_iris(return_X_y=True)
    options = dict(epochs=20, method=method, random_state=0)
    quiet = NFKNClassifier((3,), **options).fit(x, y)
    assert capsys.readouterr() == ("", "")
    shown = NFKNClassifier((3,), **options, verbose=True).fit(x, y, X_val=x, y_val=y)
    text = capsys.readouterr()
    assert text.out == ""
    assert text.err.startswith("Training on cpu, 64 bits, 150 rows\nEpoch 2/20, loss ")
    assert "validation loss" in text.err and "left" in text.err
    assert text.err.splitlines()[-1].startswith("Epoch 20/20, loss ")
    assert shown.history_.loss == quiet.history_.loss


def test_automatic_device():
    x, y = load_iris(return_X_y=True)
    model = NFKNClassifier((3,), epochs=2, device="auto", dtype="float32", random_state=0).fit(x, y)
    expected = ("cuda" if torch.cuda.is_available() else
                "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
    assert model.network_.layers[0].weight.device.type == expected
    assert model.predict_proba(x).shape == (150, 3)
    assert model.network_.layers[0].synapse(0, x[:, 0]).shape == (150, 3)


def test_classifier_losses_and_missing_values():
    X, y = load_iris(return_X_y=True)
    X[::10, 2] = np.nan
    for loss in ("sse", "cross_entropy"):
        model = NFKNClassifier((3,), 3, 3, loss=loss, epochs=100, early_stopping=True,
                               random_state=0).fit(X, y)
        assert model.score(X, y) > 0.93
        assert hasattr(model, "predict_proba") == (loss == "cross_entropy")


@pytest.mark.parametrize("input_range", ["minmax", "sigma"])
def test_numeric_inputs_need_no_scaling(input_range):
    x, y = load_iris(return_X_y=True)
    kwargs = dict(hidden_layer_sizes=(4,), epochs=5, input_range=input_range, random_state=0)
    a = NFKNClassifier(**kwargs).fit(x, y).predict_proba(x)
    z = 1000 * x - 7
    b = NFKNClassifier(**kwargs).fit(z, y).predict_proba(z)
    np.testing.assert_allclose(a, b, atol=1e-8)


def test_categorical_feature():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.integers(0, 24, 600), rng.random(600)])
    y = rng.normal(size=24)[X[:, 0].astype(int)] + X[:, 1]
    model = NFKNRegressor((), 4, categorical_features=[0], method="rprop_ls").fit(X, y)
    assert model.score(X, y) > 0.999
    assert clone(model).get_params() == model.get_params()


@pytest.mark.parametrize("order", [2, 3, 4])
def test_scale_of_hidden_weights_does_not_matter(order):
    """The MFs follow the hidden outputs, so scaling the hidden weights changes nothing."""
    x = torch.rand(200, 3, dtype=F64)
    net = NFKN([3, 4, 1], 5, order)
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


def test_divergence_gives_a_warning():
    x = torch.rand(64, 2, dtype=F64)
    y = x[:, :1].clone()
    net = NFKN([2, 3, 1])
    steps = []

    def broken(grad):  # as after a wrong calculation on a GPU
        steps.append(1)
        return grad * float("nan") if len(steps) > 6 else grad

    net.layers[0].weight.register_hook(broken)
    with pytest.warns(RuntimeWarning, match="diverged"):
        history = train(net, x, y, epochs=20, batch_size=32)
    assert len(history.loss) < 20 and torch.isfinite(net(x)).all()


@pytest.mark.parametrize("init", ["svd", "orthogonal", "linear"])
@pytest.mark.parametrize("method", ["adamw", "lbfgs", "rprop_ls"])
def test_blocks_do_not_change_the_result(monkeypatch, method, init):
    torch.manual_seed(0)
    x = torch.rand(300, 3, dtype=F64)
    x[:, 2] = (4 * x[:, 2]).floor()
    x[::17, 0] = float("nan")
    y = torch.nan_to_num(x[:, :1]) * x[:, 1:2] + x[:, 2:] / 4

    def trained():
        net = NFKN([3, 4, 4, 1], [[5, 5, None], 5, 5], [[2, 4, 1], 3, 4])
        train(net, x, y, method=method, init=init, epochs=3, batch_size=64,
              x_val=x[:100], y_val=y[:100])
        with torch.no_grad():
            return net(x)

    whole = trained()
    for module in ("network", "training", "initialization"):
        monkeypatch.setattr(f"nfkn.{module}.BLOCK_ROWS", 32)
    stored = trained()
    monkeypatch.setattr("nfkn.training.STORED_BYTES", 0)
    monkeypatch.setattr("nfkn.initialization.STORED_BYTES", 0)
    assert torch.equal(stored, trained())
    assert torch.allclose(whole, stored, rtol=1e-6)
