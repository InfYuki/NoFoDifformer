"""Batched independent copies of the implemented spectral encoder and matched MLP."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from ablations.models import AblationBank, MatchedSpectralMLP

VARIANTS = ('fixed_harmonic', 'frozen_initial', 'learned_initial', 'spectral_mlp')


class NativeSpectral(nn.Module):
    def __init__(self, nf, k, mode):
        super().__init__()
        self.bank = AblationBank(k=k, hidden_dim=32, num_freq=nf, num_layers=1,
                                Omega=50., delta_min=.25, residual=True)
        self.alpha = nn.Linear(k, 1, bias=False)
        self.bank.set_mode(mode)

    def forward(self, x):
        return self.alpha(torch.cat(self.bank(x), dim=1)).reshape(-1)


def native(nf, k, mode, seed):
    torch.manual_seed(seed)
    if mode == 'spectral_mlp':
        return MatchedSpectralMLP(nf + 1 + k * (2 * nf + 3)).double()
    return NativeSpectral(nf, k, mode).double()


def parameters(nf, k, mode):
    model = native(nf, k, mode, 1)
    result = {'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'total': sum(p.numel() for p in model.parameters()),
              'architecture': getattr(model, 'architecture', None)}
    if mode == 'spectral_mlp':
        assert result['trainable'] == nf + 1 + k * (2 * nf + 3)
    return result


class BatchedModel(nn.Module):
    """Rows are independent runs; loss must SUM their individual pointwise MSEs.

    Each LR has its own Adam parameter group. This batches computation without
    sharing parameters, gradients, optimizer moments, or validation selection.
    """
    def __init__(self, nf, k, mode, seeds, device):
        super().__init__()
        self.nf, self.k, self.mode = nf, k, mode
        examples = [native(nf, k, mode, seed) for seed in seeds]
        self.native_initial = [copy.deepcopy(m.state_dict()) for m in examples]
        if mode == 'spectral_mlp':
            self.architecture = examples[0].architecture
            for i, index in enumerate((0, 2, 4)):
                layers = [m.net[index] for m in examples]
                self.register_parameter(f'w{i}', nn.Parameter(torch.stack([m.weight.T for m in layers]).to(device)))
                if layers[0].bias is not None:
                    self.register_parameter(f'b{i}', nn.Parameter(torch.stack([m.bias for m in layers]).to(device)))
        else:
            weights = torch.stack([torch.stack([m.bank.readouts_layers[0][j].weight.reshape(-1)
                                                for j in range(k)]) for m in examples])
            biases = torch.stack([torch.stack([m.bank.readouts_layers[0][j].bias.reshape(())
                                               for j in range(k)]) for m in examples])
            self.weight = nn.Parameter(weights.to(device))
            self.bias = nn.Parameter(biases.to(device))
            self.alpha = nn.Parameter(torch.stack([m.alpha.weight.reshape(-1) for m in examples]).to(device))
            if mode == 'fixed_harmonic':
                self.register_buffer('omega', torch.stack([m.bank.harmonic_bank[0] for m in examples]).to(device))
            else:
                self.theta = nn.Parameter(torch.stack([m.bank.freq_deltas_layers[0] for m in examples]).to(device),
                                          requires_grad=mode == 'learned_initial')
                self.beta = nn.Parameter(torch.stack([m.bank.freq_bias_layers[0].reshape(1) for m in examples]).to(device),
                                         requires_grad=mode == 'learned_initial')
        self.cache = {}

    def frequencies(self):
        if self.mode == 'fixed_harmonic':
            return self.omega
        return 50. * torch.tanh((torch.cumsum(F.softplus(self.theta) + .25, dim=1) + self.beta) / 50.)

    def features(self, x):
        powers = torch.stack([x ** order for order in range(1, self.k + 1)])
        phase = powers[None, :, :, None] * self.frequencies()[:, None, None, :]
        ones = torch.ones_like(phase[:, :, :, :1])
        return torch.cat((ones, torch.sin(phase) / self.nf ** .5, torch.cos(phase) / self.nf ** .5), dim=-1)

    def forward(self, x, cache_key=None):
        if self.mode == 'spectral_mlp':
            h = x[None, :, None].expand(self.w0.shape[0], -1, -1)
            for i in range(3):
                h = torch.bmm(h, getattr(self, f'w{i}'))
                if hasattr(self, f'b{i}'):
                    h = h + getattr(self, f'b{i}')[:, None, :]
                if i < 2:
                    h = F.gelu(h)
            return h[:, :, 0]
        if cache_key is not None and self.mode != 'learned_initial':
            if cache_key not in self.cache:
                with torch.no_grad():
                    self.cache[cache_key] = self.features(x)
            features = self.cache[cache_key]
        else:
            features = self.features(x)
        h = torch.einsum('bkpf,bkf->bkp', features, self.weight) + self.bias[:, :, None]
        return torch.sum(h * self.alpha[:, :, None], dim=1)

    def native_state(self, state, index):
        if self.mode == 'spectral_mlp':
            result = {}
            for i, layer in enumerate((0, 2, 4)):
                result[f'net.{layer}.weight'] = state[f'w{i}'][index].T.cpu()
                if f'b{i}' in state:
                    result[f'net.{layer}.bias'] = state[f'b{i}'][index].cpu()
            return result
        result = {'bank.one_bias': torch.tensor(1., dtype=torch.float64),
                  'alpha.weight': state['alpha'][index].reshape(1, -1).cpu()}
        for order in range(self.k):
            result[f'bank.readouts_layers.0.{order}.weight'] = state['weight'][index, order].reshape(1, -1).cpu()
            result[f'bank.readouts_layers.0.{order}.bias'] = state['bias'][index, order].reshape(1).cpu()
        if self.mode == 'fixed_harmonic':
            result['bank.harmonic_bank'] = state['omega'][index].reshape(1, -1).cpu()
        else:
            result['bank.freq_deltas_layers.0'] = state['theta'][index].cpu()
            result['bank.freq_bias_layers.0'] = state['beta'][index].reshape(()).cpu()
        return result
