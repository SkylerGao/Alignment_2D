import torch
import PIL
import logging
import os
import imageio

import torchvision.transforms.functional as torchvision_F

from pathlib import Path
from .A_rigid_mode import Patch_Rigid

# 打包数据的类，生成可迭代的训练数据
class Patch_dataset(object):
    def __init__(self, system_info):
        self.system_info = system_info
        # 根据噪声模式调用相关函数
        if self.system_info['noise_mode'] == "rigid":
            self.patches = Patch_Rigid(self.system_info)
        # 总共训练的轮数
        self.total_step = self.system_info["total_step"]
        # 输出保存图片响应结果的路径
        self.save_root = self.system_info['out_path']
        self.time_stamp = self.system_info['timestamp']
        self.exp_name = self.system_info['exp_name']
        # 初始化patch的数量
        self.patch_numb = self.system_info['patch_numb']
        # 读取真值图像，tensor格式
        self.gt_img = self.patches.img
        # 读取真值patch区域
        self.gt_patches = self.patches.gt_patches
        # 获取图像的宽和高
        self.img_h, self.img_w = self.patches.img_h, self.patches.img_w
        # 获取图像中patch的尺寸
        self.p_h, self.p_w = self.patches.p_h, self.patches.p_w
        # 获取box的颜色配置
        self.box_colors = self.system_info["box_colors"]
        # 获取patch中的真值box角点，为绘图做准备，数据为归一化 [-1, 1] 数据
        self.gt_corners = self.patches.warp_corners_norm
        # 获取patch中的初始化box角点，为绘图做准备，数据为归一化 [-1, 1] 数据
        self.init_corners = self.patches.init_corners_norm
        # 获取patch中的真值box区域的所有坐标点，作为后续实验的输入坐标
        self.init_grids = self.patches.init_grids_norm
        # 获取patch中的添加的se2空间noise参数，为计算损失项做准备
        self.gt_noise = self.patches.noise
        # 全图的标准归一化坐标 [1, H*W, 2]
        self.init_full_grids = self.patches.full_std_grids_norm
        # 保存数据的路径
        self.save_path = os.path.join(Path(self.save_root), Path(self.exp_name + "_" + self.time_stamp))

    # 保存中间训练的结果图片
    @torch.no_grad()
    def generate_results_for_save(self, cur_step, cur_corners, pd_imgs, pd_patches, gt_batches):
        # 真值框 [3, H, W]
        boxes_gt = self.visualize_patches(self.gt_corners)
        # 优化框 [3, H, W]
        boxes_pd = self.visualize_patches(cur_corners.detach())
        # 合并图像 [3, 3*H, W]
        frame_cat = torch.cat([boxes_gt, boxes_pd, pd_imgs], dim=1)
        img_list = []
        # 处理patches的预测信息
        for i in range(self.patch_numb):
            # 添加颜色
            gt_patch = self.add_border_to_patch(gt_batches[i],
                                                border_color=self.box_colors[i])
            pd_patch = self.add_border_to_patch(pd_patches[i],
                                                border_color=self.box_colors[i])                
            img_list += [torch.cat([gt_patch.detach().cpu(), pd_patch.detach().cpu()], dim=-1)]
        # 对齐尺寸
        patches_cat = torch.cat(img_list, dim=-2)
        target_size_h = int(frame_cat.shape[1])
        target_size_w = int((target_size_h / patches_cat.shape[1]) * patches_cat.shape[2])
        patches_cat = torchvision_F.resize(patches_cat, [target_size_h, target_size_w], 
                                            interpolation=torchvision_F.InterpolationMode.BILINEAR)
        # 合并图像和patches
        final_cat = torch.cat([frame_cat, patches_cat], dim=-1)
        # 保存
        save_path = os.path.join(Path(self.save_path), Path("results_{}.png".format(cur_step)))
        
        return final_cat, save_path

    # 保存图片集成视频
    @torch.no_grad()
    def save_video(self, save_train_np_list):
        save_path = os.path.join(Path(self.save_path), Path("training_process.mp4"))    
        # 保存成 mp4
        imageio.mimsave(save_path, save_train_np_list, fps=30, macro_block_size=1)  # fps 调节播放速度

    # 在图片上绘制真值框
    # corners_norm: [B, 4, 2] 归一化空间的四个顶点坐标
    def visualize_patches(self, corners_norm):
        image_pil = torchvision_F.to_pil_image(self.gt_img).convert("RGBA")
        draw_pil = PIL.Image.new("RGBA",image_pil.size,(0,0,0,0))
        draw = PIL.ImageDraw.Draw(draw_pil)
        corners_pix_x = (corners_norm[..., 0] / self.img_w * max(self.img_h, self.img_w) + 1) / 2 * self.img_w - 0.5
        corners_pix_y = (corners_norm[..., 1] / self.img_h * max(self.img_h, self.img_w) + 1) / 2 * self.img_h - 0.5
        corners_pix = torch.stack([corners_pix_x, corners_pix_y], dim=-1)
        for i, corners in enumerate(corners_pix):
            P = [tuple(float(n) for n in corners[j]) for j in range(4)]
            draw.line([P[0],P[1],P[3],P[2],P[0]],fill=tuple(self.box_colors[i]),width=3)
        image_pil.alpha_composite(draw_pil)
        image_tensor = torchvision_F.to_tensor(image_pil.convert("RGB"))
        return image_tensor   

    # 在patch上添加颜色边缘
    def add_border_to_patch(self, patch_tensor, border_width=4, border_color=(255, 0, 0)):
        # 克隆输入避免修改原张量
        patch = patch_tensor.clone()
        C, H, W = patch.shape
        # 转换为0-255范围（如果输入是0-1）
        if patch.max() <= 1.0:
            patch = patch * 255
        # 添加边框（RGB顺序）
        border_color = torch.tensor(border_color, device=patch.device).view(3, 1, 1)
        patch[:, :border_width, :] = border_color          # 上边框
        patch[:, -border_width:, :] = border_color         # 下边框
        patch[:, :, :border_width] = border_color          # 左边框
        patch[:, :, -border_width:] = border_color         # 右边框
        
        return patch / 255.0  # 统一返回0-1范围