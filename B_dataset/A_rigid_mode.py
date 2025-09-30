import torch
import os
import logging

import numpy as np
import torchvision.transforms.functional as torchvision_F

from pathlib import Path
from PIL import Image

from B_utils import Patch_Func

class Patch_Rigid(object):
    def __init__(self, system_info):
        # 读取系统参数
        self.system_info = system_info
        # patch数量
        self.patch_numb = self.system_info["patch_numb"]
        # patch的大小(像素)
        self.p_h = self.system_info["patch_h"]
        self.p_w = self.system_info["patch_w"]
        # 旋转系数,模拟RT变换中的R, 范围[-180, +180], 单位是(度°)
        self.r_min = self.system_info["theta_min"] 
        self.r_max = self.system_info["theta_max"]
        # 平移系数,模拟RT变换中的T, 范围[-1.0, +1.0], 单位是尺度系数
        self.t_min = self.system_info["trans_min"]
        self.t_max = self.system_info["trans_max"]
        # 是否添加平移和旋转噪声
        self.add_rot = self.system_info['add_rot']
        self.add_trans = self.system_info['add_trans']
        # 是否每次生成batch，第一个batch的都固定
        self.fix_first = self.system_info["fix_first"] 
        # 定义颜色
        self.box_colors = self.system_info["box_colors"]
        # 载入图片
        self.img_pth = os.path.join(Path(self.system_info["source_path"]), Path(self.system_info["scene_name"]))
        self.img, self.img_h, self.img_w = self.load_img(self.img_pth)
        # 生成添加噪声的位姿
        # self.corn_warp_norm: 两者是归一化后的坐标
        # self.init_grids: 添加变换后的角点坐标，辅助绘图
        # self.gt_patches: 根据变换，剪裁后获得的真值patch区域
        # self.noise: 添加噪声在se2空间中的数值
        self.warp_corners_norm, self.init_corners_norm, self.init_grids_norm, self.gt_patches, self.noise = self.get_noise_patches()
        # 生成标准的归一化图像坐标 [-1, 1], 尺寸[1, H*W, 2]
        self.full_std_grids_norm = Patch_Func.image_pix_norm_grids(self.img_h, self.img_w)

    # 读取图片的相关信息
    def load_img(self, path):
        # 载入图片    
        image_raw = Image.open(path)
        # 转为tensor
        image_raw = torchvision_F.to_tensor(image_raw)
        # 读取图像的数据
        img_h = image_raw.shape[1]
        img_w = image_raw.shape[2]

        return image_raw, img_h, img_w

    # 生成噪声 patch 坐标
    def get_noise_patches(self):
        # 初始化标准 patch 的坐标, corners:[1, 4, 2], std_grids:[B,P_H*P_W,2]
        init_std_grids = Patch_Func.patch_pix_norm_grids(self.img_h, self.img_w, self.p_h, self.p_w, self.patch_numb)
        # 初始化标准 corner 的坐标
        init_corners = Patch_Func.patch_corners_norm_grids(self.img_h, self.img_w, self.p_h, self.p_w, self.patch_numb)
        # 生成加入干扰后的顶点和 patch 坐标, 坐标在图像坐标系下
        # self.corn_warp_norm: [N, 4, 2]
        # self.grid_warp_norm: [N, P_H*P_W, 2]
        # self.noise_param: [N, 3]
        corn_warp_norm, grid_warp_norm, noise_param = Patch_Func.generate_random_rigid_perturbation(init_corners, 
                                                                                                    init_std_grids, 
                                                                                                    self.r_min, self.r_max, 
                                                                                                    self.t_min, self.t_max, 
                                                                                                    self.img_h, self.img_w,
                                                                                                    self.add_rot, self.add_trans,
                                                                                                    self.patch_numb, 
                                                                                                    self.fix_first)
        # 从原始图像中剪裁出来目标区域
        gt_patches = Patch_Func.cut_regions_from_images(self.img, 
                                                        grid_warp_norm,
                                                        self.p_h, self.p_w,
                                                        self.img_h, self.img_w,
                                                        self.patch_numb)

        return corn_warp_norm, init_corners, init_std_grids, gt_patches, noise_param