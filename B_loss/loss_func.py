import torch
import torch.nn as nn

from .svd_tools import Energy_SVD
from B_model.cuda.gs_model.cuda_setup import GS_cuda_tools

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
        # SSIM 公式中的参数，约束了输出的像素需要是0-1
        self.c1 = 0.01 ** 2
        self.c2 = 0.03 ** 2 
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
            # numb_patch = pd_rgbs.shape[0]
            # reshape_pd_rgbs = pd_rgbs.reshape(numb_patch, -1, 3)
            # reshape_gt_rgbs = self.gt_patches.reshape(numb_patch, -1, 3)
            # loss_final = self.loss_l2(reshape_pd_rgbs[:, :256, :], reshape_gt_rgbs[:, :256, :])
            loss_final = self.loss_l2(pd_rgbs, self.gt_patches)
            # gt_patches = energy_patches
            gt_patches = self.gt_patches

        return loss_final, gt_patches
    
class Fused_SSIM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C1, C2, img1, img2, padding="same", train=True):
        ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = GS_cuda_tools.fused_ssim_fw(C1, C2, img1, img2, train)

        if padding == "valid":
            ssim_map = ssim_map[:, :, 5:-5, 5:-5]

        ctx.save_for_backward(img1.detach(), img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
        ctx.C1 = C1
        ctx.C2 = C2
        ctx.padding = padding

        return ssim_map

    @staticmethod
    def backward(ctx, opt_grad):
        img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = ctx.saved_tensors
        C1, C2, padding = ctx.C1, ctx.C2, ctx.padding
        dL_dmap = opt_grad
        if padding == "valid":
            dL_dmap = torch.zeros_like(img1)
            dL_dmap[:, :, 5:-5, 5:-5] = opt_grad
        grad = GS_cuda_tools.fused_ssim_bw(C1, C2, img1, img2, dL_dmap, dm_dmu1, dm_dsigma1_sq, dm_dsigma12)

        return None, None, grad, None, None, None

