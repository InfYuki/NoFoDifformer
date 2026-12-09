"""Replace only the spectral response; retain the implemented common modules."""

import copy
import hashlib
import math

import torch
from torch import nn

from models.model_DTGFKAN import GrokFormer_KAN, MultiLayerParamNonHarmonicEncoding


VARIANTS = {
    "fixed_harmonic": "Fixed harmonic bank",
    "frozen_initial": "Frozen implemented initial bank",
    "learned_initial": "Learned bank, implemented initialization",
    "learned_harmonic": "Learned bank, harmonic initialization",
    "spectral_mlp": "Spectral MLP, parameter matched",
    "single_additive": "Single additive spectral layer",
    "matched_multiple": "Multiple layers, matched $L_KN_f$",
}


def init_linear(module):
    # Same initialization as utils.init_params, without importing OGB/DGL.
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.01)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class AblationBank(MultiLayerParamNonHarmonicEncoding):
    def _construct_freqs(self, layer_idx):
        if hasattr(self, "harmonic_bank"):
            return self.harmonic_bank[layer_idx]
        return super()._construct_freqs(layer_idx)

    def set_mode(self, mode):
        if mode in ("fixed_harmonic", "learned_harmonic"):
            if self.Omega <= self.num_freq or not 0 <= self.delta_min < 1:
                raise ValueError("Harmonic comparison requires Omega > num_freq and 0 <= delta_min < 1")
            target = torch.arange(1, self.num_freq + 1, dtype=torch.float64)
            if mode == "fixed_harmonic":
                self.register_buffer("harmonic_bank", target.float().repeat(self.num_layers, 1))
                # Fixed frequencies are buffers, not inactive optimizer parameters.
                del self.freq_deltas_layers
                del self.freq_bias_layers
            else:
                s = self.Omega * torch.atanh(target / self.Omega)
                gaps = torch.cat((s[:1], s[1:] - s[:-1])) - self.delta_min
                if torch.any(gaps <= 0):
                    raise ValueError("Harmonic bank cannot be represented by these constraints")
                # Stable inverse softplus. Computed in float64 then copied to training dtype.
                theta = gaps + torch.log(-torch.expm1(-gaps))
                with torch.no_grad():
                    for delta, bias in zip(self.freq_deltas_layers, self.freq_bias_layers):
                        delta.copy_(theta)
                        bias.zero_()
                error = max((self._construct_freqs(i).double() - target).abs().max().item()
                            for i in range(self.num_layers))
                if error > 1e-5:
                    raise ValueError(f"Harmonic initialization error {error} exceeds 1e-5")
        elif mode == "frozen_initial":
            for p in (*self.freq_deltas_layers, *self.freq_bias_layers):
                p.requires_grad_(False)


class MatchedSpectralMLP(nn.Module):
    """Scalar eigenvalue -> scalar response, with exactly the target parameter count.

    Choose two hidden widths and bias flags algebraically. Every parameter is
    used in Linear/GELU computation; no padding or inactive parameters.
    """
    def __init__(self, target):
        super().__init__()
        candidates = []
        for first_bias in (True, False):
            for second_bias in (True, False):
                for output_bias in (True, False):
                    for a in range(1, min(target // (1 + int(first_bias)), 4096) + 1):
                        remaining = target - a * (1 + int(first_bias)) - int(output_bias)
                        divisor = a + int(second_bias) + 1
                        if remaining > 0 and remaining % divisor == 0:
                            b = remaining // divisor
                            candidates.append((abs(math.log(a / b)), a + b,
                                               a, b, first_bias, second_bias, output_bias))
        if not candidates:
            raise ValueError(f"Cannot match spectral budget {target}")
        _, _, a, b, ba, bb, bc = min(candidates)
        self.architecture = {"widths": [1, a, b, 1], "bias": [ba, bb, bc]}
        self.net = nn.Sequential(nn.Linear(1, a, bias=ba), nn.GELU(),
                                 nn.Linear(a, b, bias=bb), nn.GELU(),
                                 nn.Linear(b, 1, bias=bc))

    def forward(self, e):
        return [self.net(e.reshape(-1, 1))]


def fingerprint(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def make_reference(config, nclass, nfeat):
    args = {key: config[key] for key in ("nlayer", "hidden_dim", "dim", "nheads", "k",
            "num_layers", "num_freq", "Omega", "delta_min", "tran_dropout",
            "feat_dropout", "prop_dropout")}
    reference = GrokFormer_KAN(nclass=nclass, nfeat=nfeat, norm="none", residual=True, **args)
    # Change the Python class only: preserve precisely the original sampled bank.
    reference.eig_encoder.__class__ = AblationBank
    reference.apply(init_linear)
    return reference


def make_variant(reference, config, variant, matched_layers=2):
    model = copy.deepcopy(reference)
    reference_budget = sum(p.numel() for p in reference.eig_encoder.parameters())
    reference_budget += sum(p.numel() for p in reference.alpha.parameters())
    if variant == "spectral_mlp":
        model.eig_encoder = MatchedSpectralMLP(reference_budget)
        model.eig_encoder.apply(init_linear)
        model.alpha = nn.Identity()  # The MLP already returns the scalar response.
    elif variant in ("single_additive", "matched_multiple"):
        total_freq = config["num_layers"] * config["num_freq"]
        layers = 1 if variant == "single_additive" else matched_layers
        if layers < 2 and variant == "matched_multiple":
            raise ValueError("matched_layers must be >= 2")
        if total_freq % layers:
            raise ValueError(f"L_K*N_f={total_freq} must be divisible by matched_layers={layers}")
        frequencies = total_freq // layers
        if layers != config["num_layers"] or frequencies != config["num_freq"]:
            model.eig_encoder = AblationBank(k=config["k"], hidden_dim=config["dim"],
                num_layers=layers, num_freq=frequencies, Omega=config["Omega"],
                delta_min=config["delta_min"], residual=True)
            model.eig_encoder.apply(init_linear)
    else:
        model.eig_encoder.set_mode(variant)
    spectral = list(model.eig_encoder.parameters()) + list(model.alpha.parameters())
    common = {k: v for k, v in model.state_dict().items()
              if not k.startswith(("eig_encoder.", "alpha."))}
    metadata = {
        "reference_spectral_trainable": reference_budget,
        "spectral_trainable": sum(p.numel() for p in spectral if p.requires_grad),
        "spectral_total": sum(p.numel() for p in spectral),
        "total_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "common_initial_sha256": fingerprint(common),
        "initial_spectral_sha256": fingerprint({k: v for k, v in model.state_dict().items()
                                               if k.startswith(("eig_encoder.", "alpha."))}),
        "L_K": getattr(model.eig_encoder, "num_layers", None),
        "K": config["k"] if variant != "spectral_mlp" else None,
        "N_f": getattr(model.eig_encoder, "num_freq", None),
        "mlp_architecture": getattr(model.eig_encoder, "architecture", None),
    }
    return model, metadata
