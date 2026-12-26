import pytest
import torch
from torch import nn

from compbound import Box, MaxBound
from compbound.layers import run_backwards

U = 2.0**-24


def linear(weights, bias):
    m = nn.Linear(len(weights), 1).eval()
    with torch.no_grad():
        m.weight.copy_(torch.tensor([weights]))
        m.bias.fill_(bias)
    return m


@pytest.fixture(scope="module")
def mlp():
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4)
    ).eval()


def test_two_inputs_by_hand():
    # 3 terms including bias, two errors of 2 gamma_3
    m = linear([1.0, 1.0], 0.0)
    by_hand = 4 * (3 * U / (1 - 3 * U))  # 7.15e-7
    bound = MaxBound(m, torch.compile(m), Box.uniform((1, 2), 0.0, 1.0))
    assert by_hand <= bound <= by_hand * 1.000001


def test_relu_that_never_fires():
    m = nn.Sequential(linear([1.0], -4.0), nn.ReLU()).eval()
    assert MaxBound(m, torch.compile(m), Box.uniform((1, 1), 0.0, 1.0)) == 0.0


@pytest.mark.parametrize(
    "X", [Box.uniform((8, 16), -1.0, 1.0), Box.around(torch.full((8, 16), 0.3), 0.01)]
)
def test_sampling_stays_under_the_bound(mlp, X):
    torch.manual_seed(1)
    cl_model = torch.compile(mlp)
    bound = MaxBound(mlp, cl_model, X)
    with torch.no_grad():
        for _ in range(200):
            x = X.sample()
            out = mlp(x)
            assert (out - cl_model(x)).abs().max() <= bound
            assert (out - run_backwards(mlp, x)).abs().max() <= bound


def test_backwards_sum_really_differs(mlp):
    torch.manual_seed(1)
    x = Box.uniform((8, 16), -1.0, 1.0).sample()
    with torch.no_grad():
        assert not torch.equal(mlp(x), run_backwards(mlp, x))


def test_refuses_a_layer_it_has_no_rule_for():
    m = nn.Sequential(nn.Linear(4, 4), nn.Tanh()).eval()
    with pytest.raises(ValueError, match="unsupported"):
        MaxBound(m, torch.compile(m), Box.uniform((1, 4), -1.0, 1.0))


def test_refuses_a_compiled_model_of_something_else(mlp):
    other = nn.Linear(16, 4).eval()
    with pytest.raises(ValueError, match="torch.compile"):
        MaxBound(mlp, torch.compile(other), Box.uniform((1, 16), -1.0, 1.0))
