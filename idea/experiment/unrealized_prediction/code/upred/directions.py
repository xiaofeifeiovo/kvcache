"""Prediction directions in residual space (single source of truth; see MATH.md / SPEC §4).

u_t = gamma_final ⊙ (W_U[t] − mean_v W_U[v]),  û = u / ‖u‖.
Rationale: logit_t(h) = W_U[t] · (gamma ⊙ h / rms(h)); to first order in a fixed-rms neighbourhood
the log-softmax score of t is driven by (gamma ⊙ (W_U[t] − E_v W_U[v])) · h / rms(h), so û is
the residual direction whose removal most directly lowers the readout preference for t.
"""
import torch

_MEAN_CACHE = {}


def _mean_unembed(model):
    key = id(model)
    if key not in _MEAN_CACHE:
        W = model.lm_head.weight  # [V, d]
        _MEAN_CACHE[key] = W.float().mean(0)
    return _MEAN_CACHE[key]


@torch.no_grad()
def prediction_direction(model, token_ids):
    """token_ids: int, or the token ids of ' ' + answer (MATH.md: t = token_ids[0]).
    Returns the unit vector normalize(gamma_final ⊙ (W_U[t] − mean_v W_U[v])) [d_model], fp32."""
    if isinstance(token_ids, int):
        token_ids = [token_ids]
    token_ids = list(token_ids)
    if not token_ids:
        raise ValueError("empty token sequence")
    t = int(token_ids[0])
    W = model.lm_head.weight
    gamma = model.model.norm.weight.float()
    mu = _mean_unembed(model)
    u = gamma * (W[t].float() - mu)
    n = u.norm()
    if not torch.isfinite(n) or n == 0:
        raise ValueError("zero / nonfinite direction norm")
    return u / n


@torch.no_grad()
def gaussian_direction(d_model, seed, device):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    u = torch.randn(d_model, generator=g).to(device)
    return u / u.norm()
