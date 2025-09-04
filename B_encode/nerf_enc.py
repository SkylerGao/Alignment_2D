import torch
import torch.nn as nn


class SinCosEmbedding(nn.Module):
    def __init__(self, system_info, in_channels):
        super(SinCosEmbedding, self).__init__()
        self.system_info = system_info
        self.in_freqs = self.system_info['in_freq'] 
        self.device = self.system_info['device'] 
        self.in_channels = in_channels
        self.funcs = [torch.sin, torch.cos]
        self.out_channels = self.in_channels*(len(self.funcs)*self.in_freqs+1)
        self.freq_bands = 2**torch.linspace(0, self.in_freqs-1, self.in_freqs, device=self.device)

    def forward(self, x):
        shape = x.shape
        spectrum = x[...,None]*self.freq_bands
        sin,cos = spectrum.sin(), spectrum.cos()
        input_enc = torch.stack([sin, cos],dim=-2)
        x_enc = input_enc.reshape(shape[:-1] + (-1,))
        x_enc = torch.cat([x, x_enc],dim=-1)
        return x_enc