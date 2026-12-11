"""SDF models. Every model maps queries x of shape [B, 3] to signed distances of shape [B, 1].

MLPSDF          per-shape coordinate MLP baseline (notebook 02)
MoESDF          attention-weighted mixture of local planar experts with a shared residual MLP (notebook 03)
moe_sep / moe_favor  separable-residual MoE with softmax / FAVOR+ linear attention (src/efficient.py, notebook 05)
moe_kernel      MoESDF with another attention kernel / distance modulation (src/attention_kernels.py, notebook 04)
build_model     config-driven constructor shared by notebooks and src/train.py
count_parameters / mlp_parameter_count / matched_mlp_config
                parameter accounting for fair, budget-matched comparisons
farthest_point_sampling / select_anchors
                expert positions and normals from the dataset's surface samples
"""
import math

import numpy as np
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


def farthest_point_sampling(points, count, seed=42):
    """Greedy farthest point sampling. Returns `count` distinct indices into points [N, 3].

    The first index is drawn with numpy's default_rng(seed); each next index maximizes the
    distance to the already selected points. Cost O(N * count).
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('points must be a finite [N, 3] array.')
    if not 0 < count <= len(points):
        raise ValueError(f'count must be between 1 and {len(points)}.')
    ids = np.empty(count, dtype=np.int64)
    ids[0] = np.random.default_rng(seed).integers(len(points))
    closest = np.full(len(points), np.inf)
    for i in range(count):
        closest = np.minimum(closest, ((points - points[ids[i]]) ** 2).sum(axis=1))
        closest[ids[:i + 1]] = -1  # never reuse an index, even with duplicate positions
        if i + 1 < count:
            ids[i + 1] = closest.argmax()
    return ids


def select_anchors(data, count, method='fps', seed=42):
    """Expert positions p_j and outward normals n_j chosen from data['surface_points'/'surface_normals']."""
    if data is None or 'surface_points' not in data or 'surface_normals' not in data:
        raise ValueError('The MoE model needs data with surface_points and surface_normals.')
    points, normals = np.asarray(data['surface_points']), np.asarray(data['surface_normals'])
    if method == 'fps':
        ids = farthest_point_sampling(points, count, seed)
    elif method == 'random':
        ids = np.random.default_rng(seed).choice(len(points), count, replace=False)
    else:
        raise ValueError("anchor_sampling must be 'fps' or 'random'.")
    return points[ids].astype(np.float32), normals[ids].astype(np.float32)


class MoESDF(nn.Module):
    """Mixture of local planar experts with a shared residual MLP.

        s(x) = sum_j a(x, j) * (r(x - p_j, n_j, e_j) + n_j^T (x - p_j))
        a(x, j) = softmax_j(q(x)^T k_j / tau  [ - ||x - p_j||^2 / (2 sigma^2) ])

    p_j, n_j   K fixed anchors and outward unit normals from the surface samples (buffers)
    e_j        learned expert latent vectors [K, expert_feature_dim]
    k_j        learned keys [K, query_key_dim]; q(x) is an MLP 3 -> query_key_dim
    r          one MLP shared by all experts; the latent e_j makes it expert-specific
    sigma      learned Gaussian width (positive through exp), used only with distance_modulation;
               one value shared by all experts, or one per expert with per_expert_sigma

    Diagnostic options (defaults reproduce the model above exactly): key_init_scale multiplies the
    initial keys; residual=False drops r, so every expert is its tangent plane (the residual
    parameters are kept, frozen and unused, so that the random initialization is unchanged).

    Every query evaluates all K experts (brute force). Activations are [B, K, residual_hidden_dim].
    The first residual layer is linear in its concatenated input, so it is computed as
    W_x x + (b + W_n n_j + W_e e_j - W_x p_j): a [B, H] term plus a per-expert [K, H] term,
    which is exactly equal to applying the layer to the concatenation.
    """

    def __init__(self, config, anchors, normals):
        super().__init__()
        k = int(config.get('experts', 64))
        d_e = int(config.get('expert_feature_dim', 16))
        d_k = int(config.get('query_key_dim', 16))
        h_r = int(config.get('residual_hidden_dim', 32))
        l_r = int(config.get('residual_hidden_layers', 2))
        h_q = int(config.get('query_hidden_dim', 32))
        l_q = int(config.get('query_hidden_layers', 2))
        activation = config.get('activation', 'softplus')
        if min(k, d_e, d_k, h_r, l_r, h_q) <= 0 or l_q < 0:
            raise ValueError('MoE sizes must be positive (query_hidden_layers may be 0).')
        if activation not in ACTIVATIONS:
            raise ValueError(f'Unknown activation {activation!r}; choose from {sorted(ACTIVATIONS)}.')
        if config.get('attention', 'softmax') != 'softmax':
            raise ValueError('Only softmax attention is implemented.')
        anchors = torch.as_tensor(anchors, dtype=torch.float32)
        normals = torch.as_tensor(normals, dtype=torch.float32)
        if anchors.shape != (k, 3) or normals.shape != (k, 3):
            raise ValueError(f'Expected anchors and normals of shape [{k}, 3].')
        self.temperature = float(config.get('temperature', 1.0))
        if self.temperature <= 0:
            raise ValueError('temperature must be positive.')
        self.modulated = bool(config.get('distance_modulation', False))

        self.register_buffer('anchors', anchors)
        self.register_buffer('normals', normals / normals.norm(dim=1, keepdim=True))
        self.latents = nn.Parameter(torch.randn(k, d_e) / math.sqrt(d_e))
        self.keys = nn.Parameter(torch.randn(k, d_k) / math.sqrt(d_k) * float(config.get('key_init_scale', 1.0)))
        self.use_residual = bool(config.get('residual', True))

        query, width = [], 3
        for _ in range(l_q):
            query.append(nn.Linear(width, h_q))
            width = h_q
        self.query_hidden = nn.ModuleList(query)
        self.query_out = nn.Linear(width, d_k)

        self.res_x = nn.Linear(3, h_r)                  # acts on x - p_j (bias of the first layer)
        self.res_n = nn.Linear(3, h_r, bias=False)      # acts on n_j
        self.res_e = nn.Linear(d_e, h_r, bias=False)    # acts on e_j
        self.res_hidden = nn.ModuleList(nn.Linear(h_r, h_r) for _ in range(l_r - 1))
        self.res_out = nn.Linear(h_r, 1)
        self.act = ACTIVATIONS[activation]()

        if self.modulated:
            sigma = config.get('sigma_init')
            if sigma is None:  # mean distance from an anchor to its nearest other anchor
                d = torch.cdist(anchors, anchors) + torch.eye(k) * 1e9
                sigma = float(d.min(dim=1).values.mean()) if k > 1 else 1.0
            count = k if config.get('per_expert_sigma', False) else 1
            self.log_sigma = nn.Parameter(torch.full((count,), math.log(float(sigma))))
        if not self.use_residual:
            for module in [self.res_x, self.res_n, self.res_e, *self.res_hidden, self.res_out]:
                module.requires_grad_(False)
            self.latents.requires_grad_(False)

    def sigma(self):
        return self.log_sigma.exp() if self.modulated else None

    def query(self, x):
        """Query vectors q(x), shape [B, query_key_dim]."""
        h = x
        for layer in self.query_hidden:
            h = self.act(layer(h))
        return self.query_out(h)

    def attention_logits(self, x):
        logits = self.query(x) @ self.keys.T / self.temperature                  # [B, K]
        if self.modulated:
            dist2 = (x[:, None, :] - self.anchors[None, :, :]).pow(2).sum(-1)    # [B, K]
            logits = logits - dist2 / (2 * self.log_sigma.exp() ** 2)
        return logits

    def attention(self, x):
        """Normalized expert weights a(x, j), shape [B, K]."""
        return torch.softmax(self.attention_logits(x), dim=1)

    def expert_values(self, x):
        """Per-expert predictions r_j(x) + n_j^T (x - p_j), shape [B, K]."""
        if not self.use_residual:
            return x @ self.normals.T - (self.normals * self.anchors).sum(1)
        per_expert = self.res_n(self.normals) + self.res_e(self.latents) - self.anchors @ self.res_x.weight.T  # [K, H]
        h =self.act(self.res_x(x)[:, None, :] + per_expert[None, :, :])        # [B, K, H]
        for layer in self.res_hidden:
            h = self.act(layer(h))
        residual = self.res_out(h).squeeze(-1)                                   # [B, K]
        planar = x @ self.normals.T - (self.normals * self.anchors).sum(1)       # [B, K]
        return residual + planar

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 3:
            raise ValueError(f'Expected queries of shape [B, 3], got {tuple(x.shape)}.')
        return (self.attention(x) * self.expert_values(x)).sum(dim=1, keepdim=True)


def build_model(config, data=None):
    """Construct a model from a config dict. `data` is the loaded samples dict (needed by MoE)."""
    name = config.get('model', 'mlp')
    if name == 'mlp':
        return MLPSDF(config)
    if name == 'moe':
        anchors, normals = select_anchors(data, int(config.get('experts', 64)),
                                          config.get('anchor_sampling', 'fps'), int(config.get('seed', 42)))
        return MoESDF(config, anchors, normals)
    if name in ('moe_sep', 'moe_favor'):          # src/efficient.py: separable residual, softmax / FAVOR+
        from src.efficient import SeparableMoESDF
        anchors, normals = select_anchors(data, int(config.get('experts', 64)),
                                          config.get('anchor_sampling', 'fps'), int(config.get('seed', 42)))
        attention = 'favor' if name == 'moe_favor' else 'softmax'
        return SeparableMoESDF(dict(config, attention=attention), anchors, normals)
    if name == 'moe_kernel':                      # src/attention_kernels.py: attention-kernel ablations (role 3)
        from src.attention_kernels import KernelMoESDF
        anchors, normals = select_anchors(data, int(config.get('experts', 64)),
                                          config.get('anchor_sampling', 'fps'), int(config.get('seed', 42)))
        return KernelMoESDF(config, anchors, normals)
    raise ValueError(f'Unknown model {name!r}.')
