"""Montage-agnostic EEGminer ("EEGminer+"): the same learnable generalized Gaussian filters and
magnitude / correlation / PLV features as EEGminer.py, computed on 19 VIRTUAL 10-20 channels.

  x (batch, C real electrodes, T)  --W (19 x C, fixed)-->  x_v (batch, 19, T)  --> EEGminer features
  features of virtual sites (mag) or site pairs (corr / plv) that no real electrode covers are set to 0.

Because the filters and the classifier always live on the same 19 sites, a model trained on one cap
(e.g. 64-ch MET) can be loaded and fine-tuned on another (e.g. 8-ch ICU). Interpretation stays as in
EEGminer: learned frequency bands per site, and classifier weights per site / site pair.

The original EEGminer.py is unchanged; this file reuses its filter and PLV function.
"""
import numpy as np
import torch
from torch import nn

from EEGminer import GeneralizedGaussianFilter
from montage_AI import VIRTUAL, pair_mask, virtual_projection
from utils import plv_time

N_SITES = len(VIRTUAL)
FILTER_KEYS = ('filter.f_mean', 'filter.bandwidth', 'filter.shape', 'filter.group_delay')


class EEGminerPlus(nn.Module):
    """kind: 'mag' | 'corr' | 'plv'. in_shape = [C real channels, T]. ch_names: the C channel names."""

    def __init__(self, kind, in_shape, n_out, ch_names, fs=128.):
        super().__init__()
        assert kind in ('mag', 'corr', 'plv')
        assert len(ch_names) == in_shape[0], 'need one name per input channel'
        self.kind, self.in_shape, self.n_out, self.fs = kind, in_shape, n_out, fs
        self.time = in_shape[1]
        self.n_filters = 2
        W, site_mask = virtual_projection(ch_names)
        self.register_buffer('W', torch.from_numpy(W))
        self.register_buffer('site_mask', torch.from_numpy(site_mask))

        n_in = 1 if kind == 'plv' else N_SITES   # PLV shares its filters across sites, as in EEGminer
        self.filter = GeneralizedGaussianFilter(n_in, n_in * self.n_filters, self.time, sample_rate=fs,
                                                f_mean=(23., 23.), bandwidth=(44., 44.), shape=(2., 2.),
                                                inverse_fourier=kind != 'plv', affine_group_delay=False,
                                                group_delay=(20., 20.), clamp_f_mean=(1., 45.))
        if kind == 'mag':
            fmask = np.repeat(site_mask, self.n_filters)                  # site-major, like EEGminer
        else:
            fmask = np.repeat(pair_mask(site_mask), self.n_filters)       # pair-major, like EEGminer
        self.register_buffer('feat_mask', torch.from_numpy(fmask.astype(np.float32)))
        self.n_features = len(fmask)
        self.ft_bn = nn.BatchNorm1d(self.n_features, affine=False)
        self.fc_out = nn.Linear(self.n_features, n_out)
        nn.init.zeros_(self.fc_out.bias)

    def features(self, x):
        """x: (batch, C, T) -> (batch, n_features), uncovered sites / pairs = 0."""
        b = x.shape[0]
        x = torch.einsum('vc,bct->bvt', self.W, x)          # virtual 10-20 channels
        if self.kind == 'mag':
            x = self.filter(x)                               # (b, 19 * F, T)
            x = torch.sqrt((x * x).mean(-1) + 1e-12)
        elif self.kind == 'corr':
            x = self.filter(x)
            x = x.reshape(b, N_SITES, self.n_filters, self.time).transpose(-3, -2)
            x = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True) + 1e-6)
            x = torch.matmul(x, x.transpose(-2, -1)) / x.shape[-1]
            x = x.transpose(-3, -2).transpose(-2, -1).abs()
            iu = torch.triu_indices(N_SITES, N_SITES, 1)
            x = x[:, iu[0], iu[1], :]
        else:
            x = self.filter(x.unsqueeze(-2))                 # (b, 19, F, n_freq, 2)
            x = plv_time(x.transpose(-4, -3), forward_fourier=False)
            x = x.transpose(-3, -2).transpose(-2, -1)
            iu = torch.triu_indices(N_SITES, N_SITES, 1)
            x = x[:, iu[0], iu[1], :]
        return x.reshape(b, -1) * self.feat_mask

    def forward(self, x):
        x = self.ft_bn(self.features(x))
        return torch.sigmoid(self.fc_out(x))


def load_pretrained_filters(model, ckpt_path):
    """Copy only the learned filter parameters (window-length independent) from a checkpoint."""
    sd = torch.load(ckpt_path, map_location='cpu')
    own = model.state_dict()
    n = 0
    for k in FILTER_KEYS:
        if k in sd and sd[k].shape == own[k].shape:
            own[k] = sd[k].to(own[k].dtype)
            n += 1
    model.load_state_dict(own)
    return n
