import torch
import torch.nn as nn

from .svd_tools import Energy_SVD
from fused_ssim import fused_ssim

class Loss_Function(nn.Module):
    def __init__(self, system_info, gt_patches, tblogger=None):
        super(Loss_Function, self).__init__()
        self.system_info = system_info
        # 设备信息
        self.device = self.system_info['device']
        # L1损失
        self.loss_l1 = nn.L1Loss(reduction='mean')
        # L2损失
        self.loss_l2 = nn.MSELoss(reduction='mean')
        # 真值数据
        self.gt_patches = gt_patches.to(self.device)
        # 获取当前的实验类型
        self.cur_type = self.system_info['cfg_type']
        # ssim的损失权重
        self.r_ssim = 0.2
        # 能量分解操作
        if self.cur_type == "ENGS":
            # 是否使用SSIM损失
            self.use_ssim = self.system_info['use_ssim']
            self.energy_tool = Energy_SVD(self.system_info, self.gt_patches)
            
    def forward(self, pd_rgbs, step_r=None):
        if self.cur_type == "NeRF":
            loss_final = self.loss_l2(pd_rgbs, self.gt_patches)
            gt_patches = self.gt_patches

        elif self.cur_type == "BARF":
            loss_final = self.loss_l2(pd_rgbs, self.gt_patches)
            gt_patches = self.gt_patches
        
        elif self.cur_type == "3DGS":
            # r_ssim = self.system_info['r_ssim']
            # ssim_value = Fused_SSIM.apply(self.c1, self.c2, pd_rgbs.contiguous(), gt_rgbs.contiguous())
            # loss_ssim = 1. - ssim_value.mean()
            # loss_l1 = self.loss_l1(pd_rgbs, gt_rgbs)
            loss_final = self.loss_l2(pd_rgbs, self.gt_patches)
            # loss_final = (1. - r_ssim) * loss_l1 + r_ssim * loss_ssim
            gt_patches = self.gt_patches
        
        elif self.cur_type == "ANGS":
            # 生成当前进度下的能量图片
            ssim_value = fused_ssim(pd_rgbs.contiguous(), self.gt_patches.contiguous())
            loss_ssim = 1. - ssim_value.mean()
            loss_l2 = self.loss_l2(pd_rgbs, self.gt_patches)
            loss_final = (1. - self.r_ssim) * loss_l2 + self.r_ssim * loss_ssim
            # gt_patches = energy_patches
            gt_patches = self.gt_patches

        return loss_final, gt_patches
    