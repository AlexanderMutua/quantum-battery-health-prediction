import numpy as np
import pandas as pd
import pytest
import torch

from battery_health.data import FEATURES, WINDOW, window_features
from battery_health.experiment import evaluate, summarise
from battery_health.models import SmallNetwork, TorchRegressor, VariationalCircuit


def discharge(end):
    time = np.arange(0, end, 10.0)
    return time, 4.0 - 2e-4 * time - 1e-8 * time**2, 24 + 5e-3 * time


def test_features_exclude_capacity_and_duration():
    assert not {"capacity", "time_under_load", "cycle", "soh"} & set(FEATURES)


def test_features_ignore_everything_after_the_window():
    short = window_features(*discharge(1300))
    long = window_features(*discharge(3600))
    assert short == pytest.approx(long)


def test_short_discharge_is_rejected():
    with pytest.raises(ValueError):
        window_features(*discharge(WINDOW[1] - 100))


def test_quantum_model_learns_and_is_reproducible():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4))
    y = 0.8 + 0.05 * X[:, 0]
    first = TorchRegressor(VariationalCircuit, seed=1, steps=80).fit(X, y).predict(X)
    second = TorchRegressor(VariationalCircuit, seed=1, steps=80).fit(X, y).predict(X)
    np.testing.assert_allclose(first, second)
    assert np.mean((first - y) ** 2) < 0.5 * np.var(y)


def test_parameter_counts_are_comparable():
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(VariationalCircuit(4)) == 41
    assert count(SmallNetwork(4)) == 43


def test_entanglement_changes_the_circuit():
    x = torch.randn(3, 4, dtype=torch.float64)
    a, b = VariationalCircuit(4).double(), VariationalCircuit(4, entangle=False).double()
    b.load_state_dict(a.state_dict())
    assert not torch.allclose(a(x), b(x))


def test_evaluation_covers_both_directions():
    rng = np.random.default_rng(0)
    make = lambda: pd.DataFrame(rng.normal(size=(20, 4)), columns=FEATURES).assign(
        cycle=range(20), soh=np.linspace(1, 0.7, 20)
    )
    from battery_health.models import MODELS

    simple = {k: MODELS[k] for k in ("Training mean", "Ridge regression")}
    scores, _ = evaluate({"A": make(), "B": make()}, models=simple)
    assert len(summarise(scores)) == 4
    assert set(scores["test"]) == {"A", "B"}
