"""Models with a shared fit/predict interface."""
import numpy as np
import pennylane as qml
import torch
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn


class VariationalCircuit(nn.Module):
    """Data re-uploading circuit with one qubit per feature and a linear readout."""

    def __init__(self, n_features, layers=3, entangle=True):
        super().__init__()
        self.weights = nn.Parameter(0.1 * torch.randn(layers, n_features, 3))
        self.readout = nn.Linear(n_features, 1)
        wires = range(n_features)
        device = qml.device("default.qubit", wires=n_features)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            for layer in range(layers):
                for w in wires:
                    qml.RY(inputs[:, w], wires=w)
                    qml.Rot(*weights[layer, w], wires=w)
                if entangle:
                    for w in wires:
                        qml.CNOT(wires=[w, (w + 1) % n_features])
            return [qml.expval(qml.PauliZ(w)) for w in wires]

        self.circuit = circuit

    def forward(self, x):
        angles = torch.pi / 2 * torch.tanh(x)
        z = torch.stack(tuple(self.circuit(angles, self.weights)), dim=-1)
        return self.readout(z.to(x.dtype)).squeeze(-1)


class SmallNetwork(nn.Module):
    """One-hidden-layer network with about as many parameters as the circuit."""

    def __init__(self, n_features, hidden=7):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TorchRegressor:
    """Standardise inputs and target, then train a module with full-batch Adam."""

    def __init__(self, build, seed=0, steps=300, lr=0.02):
        self.build, self.seed, self.steps, self.lr = build, seed, steps, lr

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.scaler = StandardScaler().fit(X)
        self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y))
        inputs = torch.tensor(self.scaler.transform(X), dtype=torch.float64)
        target = torch.tensor((np.asarray(y) - self.y_mean) / self.y_std, dtype=torch.float64)
        self.module = self.build(X.shape[1]).double()
        optimiser = torch.optim.Adam(self.module.parameters(), lr=self.lr)
        for _ in range(self.steps):
            optimiser.zero_grad()
            loss = nn.functional.mse_loss(self.module(inputs), target)
            loss.backward()
            optimiser.step()
        return self

    def predict(self, X):
        inputs = torch.tensor(self.scaler.transform(X), dtype=torch.float64)
        with torch.no_grad():
            return self.module(inputs).numpy() * self.y_std + self.y_mean

    @property
    def n_parameters(self):
        return sum(p.numel() for p in self.module.parameters())


MODELS = {
    "Training mean": lambda seed: DummyRegressor(),
    "Ridge regression": lambda seed: make_pipeline(
        StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))
    ),
    "Random forest": lambda seed: RandomForestRegressor(
        n_estimators=300, min_samples_leaf=3, random_state=seed
    ),
    "Small neural network": lambda seed: TorchRegressor(SmallNetwork, seed),
    "VQNN": lambda seed: TorchRegressor(VariationalCircuit, seed),
    "VQNN without entanglement": lambda seed: TorchRegressor(
        lambda n: VariationalCircuit(n, entangle=False), seed
    ),
}
DETERMINISTIC = {"Training mean", "Ridge regression"}
