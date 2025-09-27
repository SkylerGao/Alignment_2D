import torch
import logging

import torch.nn as nn
import torch.nn.functional as F

from B_encode import BARF_SinCosEmbedding

class BARF_Model(nn.Module):
    def __init__(self, system_info):
        self.system_info = system_info
        logging.info('Creating BARF Model...')
        super(BARF_Model, self).__init__()
        self.system_info = system_info
        # 读取patch的信息
        self.patch_numb = self.system_info['patch_numb']
        self.p_h = self.system_info['patch_h']
        self.p_w = self.system_info['patch_w']
        # 读取mlp配置信息
        self.mlp_depth = self.system_info['mlp_depth']
        self.mlp_width = self.system_info['mlp_width']
        self.mlp_skip = self.system_info['mlp_skip']
        # 例化输入编码, 2维坐标xy输入
        self.enc_func = BARF_SinCosEmbedding(self.system_info, in_channels=2)
        # 例化模型模块, 输入是编码后的数据，输出RGB颜色
        self.mlp_components = torch.nn.ModuleList() # 需要注册进模型
        self.create_rgb_mlp(in_ch=self.enc_func.out_channels, out_ch=3)

    # 前向计算，输入是[-1, 1]的归一化图像坐标
    # 输入坐标格式：[B, H, W, 2]
    # step_r 是统一格式需求
    def forward(self, xy, step_r, proj_gs_pix=None):
        # 对输入数据进行正余弦编码
        feat = self.enc_func(xy, step_r)
        feat_start = feat.clone()
        # 前向计算
        for ii, layer in enumerate(self.mlp_components):
            # 跳跃层
            if ((ii - 2) == self.mlp_skip) and (self.mlp_skip > 0):
                feat = layer(torch.cat([feat_start, feat], dim=-1))
            else:
                feat = layer(feat)
            if ((ii - 1) < self.mlp_depth):
                feat = F.leaky_relu(feat)    
        # [patch_numb, self.h, self.w, 3]
        pd_rgbs = torch.sigmoid(feat)
        # [patch_numb, 3, self.h, self.w]
        pd_patches = pd_rgbs.permute(0, 3, 1, 2)

        return pd_patches

    # 创建合并特征出RGB的mlp网络
    def create_rgb_mlp(self, in_ch, out_ch):
        layer_define_mid = [(self.mlp_width, self.mlp_width) for ii in range(self.mlp_depth - 2)]
        # 先保存输入层
        self.mlp_components.append(torch.nn.Linear(in_ch, self.mlp_width))
        # 循环定义保存中间层
        for i, (in_c, out_c) in enumerate(layer_define_mid):
            linear = torch.nn.Linear(in_c, out_c)
            if ((i - 2) == self.mlp_skip) and (self.mlp_skip > 0):
                linear = torch.nn.Linear(in_c + in_ch, out_c)
            self.mlp_components.append(linear)
        # 保存输出
        self.mlp_components.append(torch.nn.Linear(self.mlp_width, out_ch))