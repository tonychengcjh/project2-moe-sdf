"""SDF models. Every model maps queries x of shape [B, 3] to signed distances of shape [B, 1].

MLPSDF          per-shape coordinate MLP baseline (notebook 02)
build_model     config-driven constructor shared by notebooks and src/train.py
count_parameters / mlp_parameter_count / matched_mlp_config
                parameter accounting for fair, budget-matched comparisons
"""
import torch
import torch.nn as nn

ACTIVATIONS = {
    # Softplus with a large beta is close to ReLU but has a nonzero second derivative,
    # which keeps an optional Eikonal term (gradient of the SDF w.r.t. x) well defined.
    'softplus': lambda: nn.Softplus(beta=100),
    'relu': nn.ReLU,
    'silu': nn.SiLU,
}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MLPSDF(nn.Module):
    """Coordinate MLP: 3 -> hidden_dim (x hidden_layers) -> 1, linear output layer.

    With skip=True and at least 4 hidden layers, the input coordinates are concatenated
    again at the middle layer (DeepSDF-style), which helps deeper networks keep spatial detail.
    """

    def __init__(self, config):
        super().__init__()
        hidden = int(config.get('hidden_dim', 64))
        layers = int(config.get('hidden_layers', 3))
        activation = config.get('activation', 'softplus')
        if hidden <= 0 or layers <= 0:
            raise ValueError('hidden_dim and hidden_layers must be positive.')
        if activation not in ACTIVATIONS:
            raise ValueError(f'Unknown activation {activation!r}; choose from {sorted(ACTIVATIONS)}.')
        self.skip_at = layers // 2 if config.get('skip', False) and layers >= 4 else None

        self.hidden = nn.ModuleList()
        width_in = 3
        for i in range(layers):
            extra = 3 if i == self.skip_at else 0
            self.hidden.append(nn.Linear(width_in + extra, hidden))
            width_in = hidden
        self.output = nn.Linear(hidden, 1)
        self.act = ACTIVATIONS[activation]()

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 3:
            raise ValueError(f'Expected queries of shape [B, 3], got {tuple(x.shape)}.')
        h = x
        for i, layer in enumerate(self.hidden):
            if i == self.skip_at:
                h = torch.cat([h, x], dim=1)
            h = self.act(layer(h))
        return self.output(h)


def mlp_parameter_count(hidden_dim, hidden_layers, skip=False):
    """Closed-form parameter count of MLPSDF (weights + biases)."""
    h, n = hidden_dim, hidden_layers
    total = (3 * h + h) + (n - 1) * (h * h + h) + (h + 1)
    if skip and n >= 4:
        total += 3 * h
    return total


def matched_mlp_config(target_parameters, hidden_layers=3, skip=False, **extra):
    """MLP config whose parameter count is closest to target_parameters (e.g. a MoE model)."""
    hidden = min(range(2, 4097), key=lambda h: abs(mlp_parameter_count(h, hidden_layers, skip) - target_parameters))
    return {'model': 'mlp', 'hidden_dim': hidden, 'hidden_layers': hidden_layers, 'skip': skip, **extra}


def build_model(config, data=None):
    """Construct a model from a config dict. `data` is the loaded samples dict (needed by MoE)."""
    name = config.get('model', 'mlp')
    if name == 'mlp':
        return MLPSDF(config)
    raise ValueError(f'Unknown model {name!r}.')
