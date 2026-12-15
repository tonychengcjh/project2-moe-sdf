"""Efficient attention for the MoE SDF (role 4, notebook 05).

Where the time goes. The brute-force MoESDF evaluates the residual MLP of every expert at every query:
activations of shape [B, K, H]. On an Apple M2 at K = 256 this is over 90% of the query time; the
attention logits and the softmax are 2-8% (results/efficient_attention/breakdown.csv).
Making the attention linear therefore helps only together with a cheaper expert evaluation.

Three routes, from the least to the most invasive:

TopKMoE (post hoc, no retraining)
    Same trained MoESDF. Per query, keep the k largest attention logits, renormalize the softmax over
    them, and evaluate only those k experts: activations [B, k, H] instead of [B, K, H]. The logits
    are still computed for all K experts (one [B, d] x [d, K] product, cheap). With distance
    modulation the trained attention covers about 6 experts (exp of the entropy), so a small k
    keeps almost all of the attention mass.

SeparableMoESDF, attention='softmax' (model 'moe_sep')
    Same attention as the modulated MoESDF (query MLP, keys, one learned sigma), but a separable
    residual r_j(x) = c_j^T h(x): one shared feature MLP h(x) in R^H per query, and a per-expert
    linear read-out c_j = W e_j + b computed from the expert latents e_j. Then

        s(x) = sum_j a(x, j) (n_j^T x - n_j^T p_j + c_j^T h(x))
             = (a N) . x - a . beta + (a C) . h(x)            with a = a(x, .) in R^K

    which is three matrix products: O(K (3 + H)) per query, no [B, K, H] tensor.

SeparableMoESDF, attention='favor' (model 'moe_favor')
    The same model with the softmax kernel replaced by the positive random features of
    Performers (FAVOR+). With one shared sigma the modulated logit factorizes:

        q(x) . k_j / tau - ||x - p_j||^2 / (2 sigma^2)
            = u(x) . v_j  -  ||p_j||^2 / (2 sigma^2)  -  ||x||^2 / (2 sigma^2)
        u(x) = [q(x) / sqrt(tau), x / sigma],   v_j = [k_j / sqrt(tau), p_j / sigma]

    The last term depends only on x and cancels in the normalization; the middle one is a per-expert
    weight. exp(u . v) = E_w[exp(w . u - |u|^2/2) exp(w . v - |v|^2/2)], w ~ N(0, I), so with r
    orthogonal random features phi(x), psi_j in R^r_+ the attention is a(x, j) ~ phi(x) . psi_j / Z(x),
    and the whole mixture collapses into a cache that does not depend on the query:

        z = sum_j psi_j            [r]          A = sum_j psi_j n_j^T   [r, 3]
        b = sum_j psi_j n_j.p_j    [r]          C = sum_j psi_j c_j^T   [r, H + 1]
        s(x) = (phi . (A x) - phi . b + phi . (C h(x))) / (phi . z)

    Query cost O(r (3 + H + d)), independent of K; the cache costs O(K r H) once per trained model.
    Note that this is a mixture of r "virtual" planes A_m x - b_m with residual heads C_m, gated by
    phi(x): linear attention caps the routing at rank r whatever K is.

Model construction goes through src.models.build_model ('moe_sep', 'moe_favor'), so src/train.py,
src/evaluation.py and src/run_sweep.py work unchanged with these models.
"""
import math

import torch
import torch.nn as nn

from src.models import ACTIVATIONS, MoESDF


# ---------------------------------------------------------------- random features
def orthogonal_gaussian(rows, dim, generator):
    """[rows, dim] matrix with blocks of orthogonal rows, each row with the norm of a Gaussian vector.

    Rows have the marginal distribution N(0, I_dim) and are exactly orthogonal within a block of dim
    rows (FAVOR+ orthogonal random features, which lower the estimator variance)."""
    blocks = []
    for _ in range(math.ceil(rows / dim)):
        q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=generator))
        norms = torch.randn(dim, dim, generator=generator).norm(dim=1)
        blocks.append(q.T * norms[:, None])
    return torch.cat(blocks)[:rows]


def softmax_kernel_features(u, omega, extra=None):
    """Positive random features of exp(u . v): log phi = omega u - |u|^2/2 (+ extra), in log space."""
    log_phi = u @ omega.T - 0.5 * (u * u).sum(-1, keepdim=True)
    if extra is not None:
        log_phi = log_phi + extra[:, None]
    return log_phi


# ---------------------------------------------------------------- top-k truncation of a trained MoESDF
class TopKMoE(nn.Module):
    """Evaluate a trained MoESDF with only the k experts of largest attention logit per query.

    Exact when k = K. The renormalized weights are softmax over the kept logits."""

    def __init__(self, base, k):
        super().__init__()
        if not isinstance(base, MoESDF):
            raise TypeError('TopKMoE wraps a MoESDF.')
        self.base, self.k = base, min(int(k), base.anchors.shape[0])

    @torch.no_grad()
    def kept_mass(self, x):
        """Softmax mass of the kept experts under the full attention, per query [B]."""
        weights = self.base.attention(x)
        return weights.topk(self.k, dim=1).values.sum(1)

    def forward(self, x):
        m = self.base
        logits, idx = m.attention_logits(x).topk(self.k, dim=1)                      # [B, k]
        weights = torch.softmax(logits, dim=1)
        offset = (m.normals * m.anchors).sum(1)                                     # [K]
        planar = (x[:, None, :] * m.normals[idx]).sum(-1) - offset[idx]             # [B, k]
        if not m.use_residual:
            return (weights * planar).sum(1, keepdim=True)
        per_expert = m.res_n(m.normals) + m.res_e(m.latents) - m.anchors @ m.res_x.weight.T   # [K, H]
        h = m.act(m.res_x(x)[:, None, :] + per_expert[idx])                         # [B, k, H]
        for layer in m.res_hidden:
            h = m.act(layer(h))
        values = m.res_out(h).squeeze(-1) + planar
        return (weights * values).sum(1, keepdim=True)


# ---------------------------------------------------------------- separable-residual MoE
class SeparableMoESDF(nn.Module):
    """MoE of planar experts with a separable residual; softmax (O(K)) or FAVOR+ (O(r)) attention.

        s(x) = sum_j a(x, j) (n_j^T (x - p_j) + c_j^T [h(x), 1]),   c_j = W e_j + b

    Config keys (MoESDF names where they mean the same thing)
      experts K, expert_feature_dim, query_key_dim, query_hidden_dim, query_hidden_layers, temperature,
      distance_modulation, sigma_init, activation
      residual_hidden_dim H, residual_hidden_layers   shared feature MLP h: 3 -> H (-> H ...)
      attention        'softmax' (exact) or 'favor' (linear)
      features         number r of random features for 'favor' (default 128)
      feature_seed     seed of the random projection (default: config seed)

    In eval mode the 'favor' model caches (z, A, b, C) on the first call and reuses them; train(),
    load_state_dict() and set_attention() drop the cache. The random projection is a buffer, so a saved
    checkpoint reproduces the same features.
    """

    def __init__(self, config, anchors, normals):
        super().__init__()
        k = int(config.get('experts', 64))
        d_e = int(config.get('expert_feature_dim', 16))
        d_k = int(config.get('query_key_dim', 16))
        h_r = int(config.get('residual_hidden_dim', 64))
        l_r = int(config.get('residual_hidden_layers', 2))
        h_q = int(config.get('query_hidden_dim', 32))
        l_q = int(config.get('query_hidden_layers', 2))
        activation = config.get('activation', 'softplus')
        if min(k, d_e, d_k, h_r, l_r, h_q) <= 0 or l_q < 0:
            raise ValueError('MoE sizes must be positive (query_hidden_layers may be 0).')
        if activation not in ACTIVATIONS:
            raise ValueError(f'Unknown activation {activation!r}; choose from {sorted(ACTIVATIONS)}.')
        if config.get('per_expert_sigma', False):
            raise ValueError('The separable MoE uses one shared sigma (needed for the FAVOR+ factorization).')
        anchors = torch.as_tensor(anchors, dtype=torch.float32)
        normals = torch.as_tensor(normals, dtype=torch.float32)
        if anchors.shape != (k, 3) or normals.shape != (k, 3):
            raise ValueError(f'Expected anchors and normals of shape [{k}, 3].')
        self.temperature = float(config.get('temperature', 1.0))
        if self.temperature <= 0:
            raise ValueError('temperature must be positive.')
        self.modulated = bool(config.get('distance_modulation', True))

        self.register_buffer('anchors', anchors)
        self.register_buffer('normals', normals / normals.norm(dim=1, keepdim=True))
        self.latents = nn.Parameter(torch.randn(k, d_e) / math.sqrt(d_e))
        self.keys = nn.Parameter(torch.randn(k, d_k) / math.sqrt(d_k))

        query, width = [], 3
        for _ in range(l_q):
            query.append(nn.Linear(width, h_q))
            width = h_q
        self.query_hidden = nn.ModuleList(query)
        self.query_out = nn.Linear(width, d_k)

        feats, width = [], 3
        for _ in range(l_r):
            feats.append(nn.Linear(width, h_r))
            width = h_r
        self.feature_layers = nn.ModuleList(feats)
        self.readout = nn.Linear(d_e, h_r + 1)     # c_j = W e_j + b, acting on [h(x), 1]
        self.act = ACTIVATIONS[activation]()

        if self.modulated:
            sigma = config.get('sigma_init')
            if sigma is None:
                d = torch.cdist(anchors, anchors) + torch.eye(k) * 1e9
                sigma = float(d.min(dim=1).values.mean()) if k > 1 else 1.0
            self.log_sigma = nn.Parameter(torch.full((1,), math.log(float(sigma))))

        generator = torch.Generator().manual_seed(int(config.get('feature_seed', config.get('seed', 0))))
        r = int(config.get('features', 128))
        self.register_buffer('omega', orthogonal_gaussian(r, d_k + (3 if self.modulated else 0), generator))
        self._cache = None
        self.set_attention(config.get('attention', 'softmax'))

    # ------------------------------------------------ configuration
    def set_attention(self, mode, features=None, seed=0):
        """Switch between 'softmax' and 'favor' on the same weights (optionally redraw r features)."""
        if mode not in ('softmax', 'favor'):
            raise ValueError("attention must be 'softmax' or 'favor'.")
        if features is not None:
            generator = torch.Generator().manual_seed(int(seed))
            self.omega = orthogonal_gaussian(int(features), self.omega.shape[1], generator).to(self.omega)
        self.mode = mode
        self._cache = None
        return self

    def train(self, mode=True):
        self._cache = None
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):          # .to(device) / .double(): rebuild the cache later
        self._cache = None
        return super()._apply(fn, *args, **kwargs)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        omega = state_dict.get(prefix + 'omega')
        if omega is not None and omega.shape != self.omega.shape:     # checkpoint with another r
            self.omega = torch.empty_like(omega)
        self._cache = None
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def sigma(self):
        return self.log_sigma.exp() if self.modulated else None

    # ------------------------------------------------ shared pieces
    def query(self, x):
        h = x
        for layer in self.query_hidden:
            h = self.act(layer(h))
        return self.query_out(h)

    def features(self, x):
        """[h(x), 1], shape [B, H + 1]."""
        h = x
        for layer in self.feature_layers:
            h = self.act(layer(h))
        return torch.cat([h, torch.ones_like(h[:, :1])], dim=1)

    def expert_tables(self):
        """Per-expert normals N [K, 3], offsets beta_j = n_j . p_j [K], read-outs C [K, H + 1]."""
        return self.normals, (self.normals * self.anchors).sum(1), self.readout(self.latents)

    # ------------------------------------------------ exact softmax attention
    def attention_logits(self, x):
        logits = self.query(x) @ self.keys.T / self.temperature
        if self.modulated:
            dist2 = (x[:, None, :] - self.anchors[None]).pow(2).sum(-1)
            logits = logits - dist2 / (2 * self.log_sigma.exp() ** 2)
        return logits

    def fused_logits(self, x):
        """attention_logits up to the per-query constant -|x|^2 / (2 sigma^2), which softmax cancels.

        |x - p_j|^2 = |x|^2 - 2 x.p_j + |p_j|^2, so content and distance terms become one [B, d + 3] x
        [d + 3, K] product plus a per-expert bias, without the [B, K, 3] difference tensor."""
        q = self.query(x) / self.temperature
        if not self.modulated:
            return q @ self.keys.T
        s2 = self.log_sigma.exp() ** 2
        u = torch.cat([q, x / s2], dim=1)
        v = torch.cat([self.keys, self.anchors], dim=1)
        return torch.addmm(-self.anchors.pow(2).sum(1) / (2 * s2), u, v.T)

    # ------------------------------------------------ FAVOR+ attention
    def _query_vectors(self, x):
        q = self.query(x) / math.sqrt(self.temperature)
        return torch.cat([q, x / self.log_sigma.exp()], 1) if self.modulated else q

    def _key_vectors(self):
        """v_j and the per-expert log weight -||p_j||^2 / (2 sigma^2)."""
        k = self.keys / math.sqrt(self.temperature)
        if not self.modulated:
            return k, torch.zeros(len(k), device=k.device)
        sigma = self.log_sigma.exp()
        return torch.cat([k, self.anchors / sigma], 1), -self.anchors.pow(2).sum(1) / (2 * sigma ** 2)

    def key_features(self):
        """psi_j [K, r] and the per-feature log scale s [r] with max_j psi_jm = 1.

        Both sides are rescaled per feature m (psi by exp(-s_m), phi by exp(+s_m)), which leaves every
        product phi . psi_j unchanged and keeps both in float range even for a small sigma."""
        v, log_w = self._key_vectors()
        log_psi = softmax_kernel_features(v, self.omega, log_w)
        log_scale = log_psi.max(dim=0).values
        return torch.exp(log_psi - log_scale), log_scale

    def query_features(self, x, log_scale):
        """phi(x) [B, r], rescaled per query by exp(-max) (cancels in the normalization).
        The largest entry is 1 where z >= 1, so the normalizer phi . z is at least 1."""
        log_phi = softmax_kernel_features(self._query_vectors(x), self.omega) + log_scale
        return torch.exp(log_phi - log_phi.max(dim=1, keepdim=True).values)

    def precompute(self):
        """The query-independent cache of the linear model: z [r], A [r, 3], b [r], C [r, H + 1], s [r]."""
        psi, log_scale = self.key_features()
        normals, beta, readout = self.expert_tables()
        return {'z': psi.sum(0), 'A': psi.T @ normals, 'b': psi.T @ beta, 'C': psi.T @ readout,
                'log_scale': log_scale}

    def cache_bytes(self):
        cache = self.precompute()
        return sum(t.numel() * t.element_size() for t in cache.values())

    # ------------------------------------------------ outputs
    def attention(self, x):
        """Normalized weights a(x, j) [B, K] (explicit; for diagnostics, O(K) also for 'favor')."""
        if self.mode == 'softmax':
            return torch.softmax(self.attention_logits(x), dim=1)
        psi, log_scale = self.key_features()
        scores = self.query_features(x, log_scale) @ psi.T
        return scores / scores.sum(1, keepdim=True)

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 3:
            raise ValueError(f'Expected queries of shape [B, 3], got {tuple(x.shape)}.')
        if self.mode == 'softmax':
            a = torch.softmax(self.fused_logits(x), dim=1)                          # [B, K]
            normals, beta, readout = self.expert_tables()
            mixed = a @ torch.cat([normals, beta[:, None], readout], dim=1)         # [B, 3 + 1 + H + 1]
            return (mixed[:, :3] * x).sum(1, keepdim=True) - mixed[:, 3:4] \
                + (mixed[:, 4:] * self.features(x)).sum(1, keepdim=True)
        if self.training or self._cache is None:
            cache = self.precompute()
            if not self.training and not torch.is_grad_enabled():
                self._cache = cache
        else:
            cache = self._cache
        phi = self.query_features(x, cache['log_scale'])                            # [B, r]
        num = ((phi @ cache['A']) * x).sum(1, keepdim=True) - phi @ cache['b'][:, None] \
            + ((phi @ cache['C']) * self.features(x)).sum(1, keepdim=True)
        return num / (phi @ cache['z'][:, None])


# ---------------------------------------------------------------- post-hoc FAVOR+ of a trained attention
@torch.no_grad()
def favor_attention(model, x, features, seed=0, sigma_scale=1.0):
    """FAVOR+ estimate and exact value of the attention of a trained MoESDF or SeparableMoESDF.

    sigma_scale multiplies the learned sigma in both (to show how the estimate degrades as the
    attention becomes more local). Returns (approx [B, K], exact [B, K]); rows sum to one."""
    if model.modulated and model.log_sigma.numel() != 1:
        raise ValueError('FAVOR+ needs one shared sigma (per_expert_sigma breaks the factorization).')
    tau = model.temperature
    u, v = model.query(x) / math.sqrt(tau), model.keys / math.sqrt(tau)
    log_w = torch.zeros(len(v), device=x.device, dtype=x.dtype)
    if model.modulated:
        sigma = model.log_sigma.exp() * sigma_scale
        u, v = torch.cat([u, x / sigma], 1), torch.cat([v, model.anchors / sigma], 1)
        log_w = -model.anchors.pow(2).sum(1) / (2 * sigma ** 2)
    omega = orthogonal_gaussian(int(features), u.shape[1], torch.Generator().manual_seed(int(seed))).to(x)
    log_psi = softmax_kernel_features(v, omega, log_w)
    log_scale = log_psi.max(dim=0).values
    log_phi = softmax_kernel_features(u, omega) + log_scale
    approx = torch.exp(log_phi - log_phi.max(1, keepdim=True).values) @ torch.exp(log_psi - log_scale).T
    exact = torch.softmax(u @ v.T + log_w, dim=1)        # the -|x|^2 / (2 sigma^2) term cancels
    return approx / approx.sum(1, keepdim=True), exact
