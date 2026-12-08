import numpy as np
import torch
import torch.nn as nn

TWO_PI = 2 * np.pi
ACTIVATIONS = ("tanh", "sigmoid", "relu")
H_LIST = (1, 2, 3, 4, 6, 8, 16, 32, 64)
H_2D_LIST = (16, 64, 128)
SEEDS = (0, 1, 2)

_ACTIVATION_LAYERS = {"tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "relu": nn.ReLU}


def scale_x(x):
    return x / TWO_PI


def to_tensor(arr):
    return torch.tensor(arr, dtype=torch.float32)


def target_2d(x):
    return (np.sin(x[:, 0]) * np.cos(x[:, 1])).reshape(-1, 1)


def make_1d_data(n_train=200, n_test=500, seed=42, fn=np.sin):
    rng = np.random.RandomState(seed)
    x_train = rng.uniform(-TWO_PI, TWO_PI, size=(n_train, 1))
    x_test = rng.uniform(-TWO_PI, TWO_PI, size=(n_test, 1))
    return x_train, fn(x_train), x_test, fn(x_test)


def make_2d_data(n_train=2000, n_test=2000, seed=42):
    rng = np.random.RandomState(seed)
    x_train = rng.uniform(-TWO_PI, TWO_PI, size=(n_train, 2))
    x_test = rng.uniform(-TWO_PI, TWO_PI, size=(n_test, 2))
    return x_train, target_2d(x_train), x_test, target_2d(x_test)


def to_tensors(x_train, y_train, x_test, y_test):
    return (
        to_tensor(scale_x(x_train)),
        to_tensor(y_train),
        to_tensor(scale_x(x_test)),
        to_tensor(y_test),
    )


class ShallowNN(nn.Module):
    def __init__(self, n_in, n_hidden, activation="tanh"):
        super().__init__()
        if activation not in _ACTIVATION_LAYERS:
            raise ValueError(f"unknown activation: {activation}")
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.activation = activation
        self.hidden = nn.Linear(n_in, n_hidden)
        self.output = nn.Linear(n_hidden, 1)
        self.act = _ACTIVATION_LAYERS[activation]()

    def forward(self, x):
        return self.output(self.act(self.hidden(x)))

    def neuron_contributions(self, x):
        with torch.no_grad():
            return (self.act(self.hidden(x)) * self.output.weight).numpy()


def train_model(n_in, n_hidden, activation, X_tr, y_tr, X_te, y_te,
                epochs=4000, lr=0.01, seed=42, on_progress=None):
    torch.manual_seed(seed)
    model = ShallowNN(n_in, n_hidden, activation)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_tr), y_tr)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if on_progress is not None and (epoch + 1) % 100 == 0:
            on_progress(epoch + 1, epochs, history[-1])

    model.eval()
    with torch.no_grad():
        test_mse = criterion(model(X_te), y_te).item()
    return model, test_mse, history


def predict(model, x):
    with torch.no_grad():
        return model(to_tensor(scale_x(x))).numpy()


def contributions(model, x):
    return model.neuron_contributions(to_tensor(scale_x(x)))


def export_model(model):
    return {
        "n_in": model.n_in,
        "n_hidden": model.n_hidden,
        "activation": model.activation,
        "state_dict": model.state_dict(),
    }


def load_model(entry):
    model = ShallowNN(entry["n_in"], entry["n_hidden"], entry["activation"])
    model.load_state_dict(entry["state_dict"])
    model.eval()
    return model
