"""Signed, row-normalized graph filtering for a frozen classifier's logits."""
import torch


MIN_ROW_MASS = 1e-4


def spectral_logit_residual(eigenvalues, eigenvectors, logits):
    """Return (Sz)/(S1) - z, with zero correction for small or negative row mass."""
    values = torch.cat((logits, torch.ones_like(logits[:, :1])), dim=1)
    # Use full fp32 precision for the row-mass threshold, including on Ampere.
    # The classifier's own matrix multiplications retain their original settings.
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        if logits.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        projected = eigenvectors.transpose(0, 1).matmul(values)
        mixed = eigenvectors.matmul((1 - eigenvalues.reshape(-1, 1)) * projected)
    finally:
        if logits.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
    mass = mixed[:, -1:]
    correction = mixed[:, :-1] / mass.clamp_min(MIN_ROW_MASS) - logits
    return torch.where(mass > MIN_ROW_MASS, correction, torch.zeros_like(correction))


def filter_logits(logits, residual, strength):
    """Apply a signed residual strength; zero exactly recovers the backbone."""
    return logits if strength == 0 else logits + strength * residual


class SpectralLogitFilter(torch.nn.Module):
    """Inference head: head = SpectralLogitFilter(frozen_t); scores = head(e, u, backbone(e, u, x))."""

    def __init__(self, strength):
        super().__init__()
        self.strength = float(strength)

    def forward(self, eigenvalues, eigenvectors, logits):
        if self.strength == 0:
            return logits
        residual = spectral_logit_residual(eigenvalues, eigenvectors, logits)
        return filter_logits(logits, residual, self.strength)
