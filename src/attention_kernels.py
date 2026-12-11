"""Attention kernels and distance modulations for the MoE SDF (role 3, notebook 04).

KernelMoESDF is the MoESDF of src/models.py (same experts, residual MLP, query network and keys) with a
configurable attention logit. Every kernel has the form

    a(x, j) = softmax_j( c(x, j) + log g(||x - p_j||) )

with the content term c(x, j) = q(x)^T k_j / tau and a decreasing distance modulation g. In terms of
rho = ||x - p_j|| / sigma (sigma learned, one shared value or one per expert):

    kernel      c(x, j)       log g(d)                                   tail          note
    softmax     q.k / tau     0                                          none          plain attention, eq. (3)
    gaussian    q.k / tau     -rho^2 / 2                                 exp(-d^2)     = MoESDF distance_modulation
    laplace     q.k / tau     -rho                                       exp(-d)       cusp at d = 0
    cauchy      q.k / tau     -2 log(1 + rho^2 / 4)                      d^-4          polynomial (Student-t, 2 dof)
    compact     q.k / tau     log[(1 - t)_+^4 (1 + 4t)], t = rho/sqrt(20)  0 for d >= R  Wendland C2, R = sqrt(20) sigma
    learned     q.k / tau     -sum_m softplus(theta_m) (d / sigma_0)^m    learned       m = 1..4, monotone by design
    distance    0             -rho^2 / 2                                 exp(-d^2)     pure Gaussian kernel, no q / k

gaussian, cauchy and compact have the same curvature at d = 0 for the same sigma (log g = -rho^2/2 + O(rho^4)),
so with the shared initial sigma they start from the same local behavior and differ only in the tail.
laplace has a cusp at 0. learned starts as the Gaussian (theta_2 gives 1/2, the others 10^-3) on the fixed
scale sigma_0 = sigma_init, and can move towards a Laplace-like (m = 1) or a flatter-top (m = 3, 4) profile.

compact gives exactly zero weight to experts beyond the radius R. A query with no expert inside R (only far
from the surface) falls back to its nearest anchor, which then has weight 1; with a single active expert
the weight is 1 regardless of g, so the prediction is continuous when that expert leaves the support.

Config keys (on top of the MoESDF ones): model 'moe_kernel', kernel (above), per_expert_sigma, temperature,
sigma_init. Construction goes through src.models.build_model, so src/train.py, src/evaluation.py,
src/run_sweep.py and src.efficient.TopKMoE (which calls attention_logits) work unchanged.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import MoESDF

KERNELS = ('softmax', 'gaussian', 'laplace', 'cauchy', 'compact', 'learned', 'distance')
COMPACT_RADIUS = math.sqrt(20.0)        # R / sigma: Wendland C2 with the Gaussian's curvature at d = 0
LEARNED_POWERS = (1, 2, 3, 4)


def inverse_softplus(y):
    return math.log(math.expm1(y))


def log_modulation(kernel, dist2, sigma, coefficients=None):
    """log g for squared distances dist2 [B, K] and sigma (scalar tensor or [K]). -inf outside a compact support."""
    if kernel == 'gaussian' or kernel == 'distance':
        return -dist2 / (2 * sigma ** 2)
    if kernel == 'cauchy':
        return -2.0 * torch.log1p(dist2 / (4 * sigma ** 2))
    dist = torch.sqrt(dist2 + 1e-12)                 # finite gradient at an anchor
    if kernel == 'laplace':
        return -dist / sigma
    if kernel == 'compact':
        t = dist / (COMPACT_RADIUS * sigma)
        tc = t.clamp(max=1 - 1e-6)
        inside = 4 * torch.log1p(-tc) + torch.log1p(4 * tc)
        return torch.where(t < 1, inside, torch.full_like(inside, -math.inf))
    if kernel == 'learned':
        rho = dist / sigma
        weights = F.softplus(coefficients)
        return -sum(w * rho ** m for w, m in zip(weights, LEARNED_POWERS))
    raise ValueError(f'No distance modulation for kernel {kernel!r}.')


class KernelMoESDF(MoESDF):
    """MoESDF with a configurable attention kernel (see the module docstring)."""

    def __init__(self, config, anchors, normals):
        kernel = config.get('kernel', 'gaussian')
        if kernel not in KERNELS:
            raise ValueError(f'Unknown kernel {kernel!r}; choose from {KERNELS}.')
        per_expert = bool(config.get('per_expert_sigma', False))
        if per_expert and kernel in ('softmax', 'learned'):
            raise ValueError(f'per_expert_sigma has no effect for kernel {kernel!r}.')
        # The parent creates log_sigma (shared or per expert, initialized at sigma_init or the mean
        # nearest-anchor distance) whenever distance_modulation is on.
        super().__init__(dict(config, distance_modulation=kernel != 'softmax', attention='softmax'), anchors, normals)
        self.kernel = kernel
        if kernel == 'learned':
            self.log_sigma.requires_grad_(False)     # fixed scale sigma_0; the coefficients carry the shape
            init = [0.5 if m == 2 else 1e-3 for m in LEARNED_POWERS]
            self.coefficients = nn.Parameter(torch.tensor([inverse_softplus(v) for v in init]))
        if kernel == 'distance':                     # no content term: q and the keys are unused
            for module in [*self.query_hidden, self.query_out]:
                module.requires_grad_(False)
            self.keys.requires_grad_(False)

    def content_logits(self, x):
        """q(x)^T k_j / tau, shape [B, K] (zeros for the pure distance kernel)."""
        if self.kernel == 'distance':
            return torch.zeros(len(x), self.anchors.shape[0], device=x.device, dtype=x.dtype)
        return self.query(x) @ self.keys.T / self.temperature

    def distance_logits(self, x):
        """log g(||x - p_j||), shape [B, K]; zeros for the plain softmax kernel."""
        dist2 = (x[:, None, :] - self.anchors[None, :, :]).pow(2).sum(-1)
        if self.kernel == 'softmax':
            return torch.zeros_like(dist2)
        log_g = log_modulation(self.kernel, dist2, self.log_sigma.exp(), getattr(self, 'coefficients', None))
        if self.kernel == 'compact':
            empty = torch.isinf(log_g).all(dim=1, keepdim=True)
            nearest = F.one_hot(dist2.argmin(dim=1), dist2.shape[1]).bool()
            log_g = torch.where(empty & nearest, torch.zeros_like(log_g), log_g)
        return log_g

    def attention_logits(self, x):
        return self.content_logits(x) + self.distance_logits(x)

    @torch.no_grad()
    def profile(self, distances):
        """g(d) / g(0) on a 1-D tensor of distances, per expert if sigma is per expert: [len(d)] or [K, len(d)]."""
        if self.kernel == 'softmax':
            return torch.ones_like(distances)
        sigma = self.log_sigma.exp()
        d2 = distances.pow(2)
        if sigma.numel() > 1:
            d2, sigma = d2[None, :], sigma[:, None]
        return log_modulation(self.kernel, d2, sigma, getattr(self, 'coefficients', None)).exp()

    def support_radius(self):
        """R for the compact kernel (scalar or [K]), None otherwise."""
        return COMPACT_RADIUS * self.log_sigma.exp() if self.kernel == 'compact' else None
