import torch
import math
import torch.nn as nn

class BARF_SinCosEmbedding(nn.Module):
    def __init__(self, system_info, in_channels):
        super(BARF_SinCosEmbedding, self).__init__()
        self.system_info = system_info
        self.in_freqs = self.system_info['in_freq'] 
        self.device = self.system_info['device']
        self.barf_st = self.system_info['barf_st']
        self.barf_ed = self.system_info['barf_ed']
        self.in_channels = in_channels
        self.funcs = [torch.sin, torch.cos]
        self.out_channels = self.in_channels*(len(self.funcs)*self.in_freqs+1)
        self.freq_bands = 2**torch.arange(0, self.in_freqs, device=self.device)*math.pi
    
    def forward(self, xy_grid, step_r):
        xy_grid_flat = xy_grid.reshape(xy_grid.shape[0], -1, 2)
        # [patch_numb, ph*pw, 2, 8]
        spectrum = xy_grid_flat[..., None] * self.freq_bands
        # 论文公式11
        sin, cos = spectrum.sin(), spectrum.cos()
        # [patch_numb, ph*pw, 2, 2, 8]
        input_enc = torch.stack([sin, cos],dim=-2)
        # [patch_numb, ph*pw, 2*2*8]
        input_enc = input_enc.reshape([xy_grid_flat.shape[0], xy_grid_flat.shape[1], -1])
        alpha = (step_r - self.barf_st) / (self.barf_ed - self.barf_st) * self.in_freqs
        k = torch.arange(self.in_freqs, dtype=torch.float32, device=self.device)
        # weight:[self.freq]
        weight = (1 - (alpha-k).clamp_(min = 0, max = 1).mul_(math.pi).cos_()) / 2.
        shape = input_enc.shape
        # shape:[N, 32]
        input_enc = input_enc.reshape(-1, self.in_freqs) * weight
        input_enc = input_enc.reshape(shape)
        # [patch_numb, ph*pw, 2*2*8+2]
        input_enc = torch.cat([xy_grid_flat, input_enc], dim=-1)
        
        return input_enc.reshape(xy_grid.shape[0], xy_grid.shape[1], xy_grid.shape[2], -1)
    