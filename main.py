import argparse
import setproctitle
import logging
import torch
import random
import os 
import torchvision

import torch.nn as nn
import numpy as np

from tqdm import tqdm
from pathlib import Path

from B_model import GS_Model
from B_model import ANGS_Model
from B_model import NeRF_Model
from B_model import BARF_Model
from B_config import Load_config
from B_dataset import Patch_dataset
from B_optimizer import Align_Optimizer
from B_loss import Loss_Function
from B_utils import Log_config
from B_utils import Tensorboard_config
from B_utils import Evaluate_Table
from B_utils import Patch_Func


class Alignment_Engine(object):
    def __init__(self, system_info):
        self.system_info = system_info
        # 初始化Tensorboard
        self.tblogger = Tensorboard_config(self.system_info).tblogger
        # 生成训练数据
        self.patch_data = Patch_dataset(self.system_info)
        # 生成优化器
        self.opt_tools = Align_Optimizer(self.system_info)
        # 评估结果计算
        self.eval_tool = Evaluate_Table(self.system_info)
        # 读取参数
        self.total_step = self.system_info["total_step"]
        self.patch_numb = self.system_info["patch_numb"]
        self.total_step = self.system_info["total_step"]
        self.save_video = self.system_info['video']
        self.device = self.system_info['device']
        self.save_step = self.system_info['save_step']
        self.fix_first = self.system_info["fix_first"]
        # 图像和patch的尺寸信息
        self.img_h, self.img_w = self.patch_data.img_h, self.patch_data.img_w
        self.p_h, self.p_w = self.patch_data.p_h, self.patch_data.p_w
        # patch像素归一化坐标 [N, p_h, p_w, 2]
        self.init_grids = self.patch_data.init_grids.to(self.device).reshape(self.patch_numb, self.p_h, self.p_w, 2)
        # corners归一化坐标
        self.init_corners = self.patch_data.init_corners.to(self.device)
        # 全图像素归一化坐标 [1, h*w, 2]
        self.init_full_grids = self.patch_data.init_full_grids.to(self.device)
        # 真值RGB
        self.gt_patches = self.patch_data.gt_patches.to(self.device)
        # 真值se3噪声 [N, 3]
        self.gt_noise = self.patch_data.gt_noise
        # 如果保存视频，视频的缓存容器
        self.video_frames = []
        # 如果保存性能分数，需要保存训练过程的缓存图片
        self.step_patches = []
        self.step_se3 = []
        # 可学习参数：刚体变换
        self.lie_groups = self.register_params_Rigid(self.device)        
        
        # 例化模型, 并将相应的可学习参数放进优化器
        if self.system_info['cfg_type'] == "NeRF":
            self.model = NeRF_Model(self.system_info).to(self.device)
            # 包含两部分信息，一部分模型的，一部分位姿的
            self.optimizer = self.opt_tools.generate_optimizer_NeRF(self.model, self.lie_groups)
        if self.system_info['cfg_type'] == "BARF":
            self.model = BARF_Model(self.system_info).to(self.device)
            # 包含两部分信息，一部分模型的，一部分位姿的
            self.optimizer = self.opt_tools.generate_optimizer_BARF(self.model, self.lie_groups)
        # 例化模型, 并将相应的可学习参数放进优化器
        if self.system_info['cfg_type'] == "3DGS":
            self.model = GS_Model(self.system_info, self.img_h, self.img_w).to(self.device)
            # 包含两部分信息，一部分模型的，一部分位姿的
            self.optimizer = self.opt_tools.generate_optimizer_GS(self.model, self.lie_groups)
        # 例化模型, 并将相应的可学习参数放进优化器
        if self.system_info['cfg_type'] == "ANGS":
            self.model = ANGS_Model(self.system_info, self.img_h, self.img_w).to(self.device)
            # 包含两部分信息，一部分模型的，一部分位姿的
            self.optimizer = self.opt_tools.generate_optimizer_ANGS(self.model, self.lie_groups)
        # 生成损失函数
        self.loss_func = Loss_Function(self.system_info, self.gt_patches, self.tblogger)

        self.use_gt_pose = False

    # 训练过程
    def forward(self):
        logging.info('Start Training...')
        # 初始化进度条
        progress_bar = tqdm(total = self.total_step, desc='Training:',
                bar_format='{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt} {postfix}]', ncols=100)
        for step in range(self.total_step):
            # 损失累加量
            self.optimizer.zero_grad()
            step_r = step / self.total_step
            # 处理第一个刚体变换
            self.handle_fix_first(self.fix_first)            
            pd_patches = self.model(self.init_grids, self.se2_tt, self.se2_rr, step_r, self.gt_noise)
            # 损失数值, 具体的计算过程在函数内部
            loss_value, gt_patches_processed = self.loss_func(pd_patches, step_r)
            # 反向传播
            loss_value.backward()
            # 更新梯度信息
            self.optimizer.step()
            # 保存训练的中间结果
            self.save_for_scores_and_visualize(step, step_r, self.step_patches, pd_patches, gt_patches_processed, self.step_se3)
            # # 更新进度条
            progress_bar.set_postfix_str('AveLoss:{:^7.9f}'.format(loss_value))
            progress_bar.update()
        # 关闭进度条    
        progress_bar.close()
        # 输出性能参数结果
        self.generate_eval_results(self.step_patches, gt_patches_processed, self.step_se3, self.gt_noise)


    # 获取当前经过空间变换后的结果
    # patch_xy_norm: [B, X, 2]
    def get_current_transform(self, patch_xy_norm, use_gt=False):
        gs_task = False
        # ANGS需要反投影高斯回Patch
        if self.system_info['cfg_type'] == "ANGS":
            gs_pos_norm = self.model.gs_position
            gs_task = True

        if self.system_info['noise_mode'] == "rigid":
            # 如果用真值，就直接变换
            if use_gt:
                trans_patch = Patch_Func.warp_grid_rigid(patch_xy_norm, self.gt_noise.to(self.device))
                if gs_task:
                    # 将初始化的高斯点(图像坐标系)投影回patch坐标系
                    gs_in_patch = Patch_Func.proj_pix_norm_img2patch(gs_pos_norm[None].to(self.device), 
                                                                        self.gt_noise.to(self.device), 
                                                                        self.p_h, self.p_w, 
                                                                        self.img_h, self.img_w)
                else:
                    gs_in_patch = None

                return trans_patch, gs_in_patch
            # 固定数据
            if self.fix_first:
                self.se2_tt.data[0] = 0. 
                self.se2_rr.data[0] = 0.
            # [B, 3]
            cur_se2_param = torch.cat([self.se2_tt, self.se2_rr], dim=-1)
            # 对标准输入做当前可学习参数的变换
            # 输出 [B, C, 2]
            trans_patch = Patch_Func.warp_grid_rigid(patch_xy_norm, cur_se2_param)
            
            if gs_task:
                # 将归一化图像像素投影回patch的标准像素，ANGS会用到判定锚点
                gs_in_patch = Patch_Func.proj_pix_norm_img2patch(gs_pos_norm[None].to(self.device), 
                                                                    cur_se2_param.to(self.device), 
                                                                    self.p_h, self.p_w, 
                                                                    self.img_h, self.img_w)
            else:
                gs_in_patch = None

        # trans_patch: patch 变换到 image 的全局坐标
        # gs_in_patch: 高斯点 变换到 patch 的全局坐标
        return trans_patch, gs_in_patch

    # 处理第一个刚体变换不动
    def handle_fix_first(self, fix_first):
        if fix_first:
            self.se2_tt.data[0] = 0. 
            self.se2_rr.data[0] = 0.

    # 注册可学习参数
    def register_params_Rigid(self, device):
        # 初始化可学习参数        
        self.se2_rr = nn.Parameter(torch.zeros((self.patch_numb, 1), device=device, requires_grad=True))
        self.se2_tt = nn.Parameter(torch.zeros((self.patch_numb, 2), device=device, requires_grad=True))

        # 学习速率
        self.tt_lr = self.system_info["lr_trans"]
        self.rr_lr = self.system_info["lr_rot"]
        # 合并成参数组
        param_groups = [{"params":self.se2_tt, 'lr': self.tt_lr, "name": "se2_tt"},
                        {"params":self.se2_rr, 'lr': self.rr_lr, "name": "se2_rr"}]
        return param_groups

    # 保存并且可视化
    @torch.no_grad()
    def save_for_scores_and_visualize(self, step, step_r, step_patches, pds, gts, step_se3):
        # 如果没有保存路径，就创建路径
        os.makedirs(self.patch_data.save_path, exist_ok=True)
        # 如果需要保存视频，那每一帧都存
        if self.save_video:
            dashboard, img_save_path = self.generate_dashboard_image(pds, gts, step, step_r)
            # 转成numpy并且保存
            np_images = (dashboard.permute(1, 2, 0).cpu().detach().numpy()) * 255
            self.video_frames += [np_images.clip(0, 255).astype("uint8")]            
        
        # 按指定间隔保存图像
        if (step % self.save_step == 0):
            dashboard, img_save_path = self.generate_dashboard_image(pds, gts, step, step_r, step_patches)
            # 保存位姿信息
            step_se3 += [torch.cat([self.se2_tt, self.se2_rr], dim=-1)]
            # 保存图像
            torchvision.utils.save_image(dashboard, img_save_path)
        
        # 训练的最后一轮也需要保存, 如果还需要保存视频，就写入MP4
        if (step == (self.total_step - 1)):
            dashboard, img_save_path = self.generate_dashboard_image(pds, gts, step, step_r, step_patches)
            # 保存位姿信息
            step_se3 += [torch.cat([self.se2_tt, self.se2_rr], dim=-1)]
            # 保存图像
            torchvision.utils.save_image(dashboard, img_save_path)
            # 保存视频
            if self.save_video:
                self.patch_data.save_video(self.video_frames)

        # 更新容器
        self.step_patches = step_patches
        self.step_se3 = step_se3

    # 综合所有数据合并成结果图像, 方便保存查看，或者合并视频
    @torch.no_grad()
    def generate_dashboard_image(self, pd_patches, gt_batches, step, step_r, step_patches=None):
        # full_img_grids, gs_in_patch = self.get_current_transform(self.init_full_grids, use_gt=False)
        # full_img_grids = full_img_grids.reshape(1, self.img_h, self.img_w, -1)
        # # 全图渲染
        # pd_entire_imgs = self.model(full_img_grids, step_r, gs_in_patch).detach().cpu().squeeze(0)
        pd_entire_imgs = torch.zeros([3, self.img_h, self.img_w])
        # 缓存结果
        if step_patches is not None:
            step_patches += [pd_patches]
        pd_patches_cpu = pd_patches.cpu()
        gt_batches_cpu = gt_batches.cpu()
        # 保存信息生成
        # final_board: 合并之后的面板图像
        # img_save_path: 图像的保存路径
        # trans_corners = self.get_current_transform(self.init_corners, use_gt=self.use_gt_pose).detach().cpu()
        trans_corners, _ = self.get_current_transform(self.init_corners, use_gt=self.use_gt_pose)
        trans_corners = trans_corners.detach().cpu()
        final_board, img_save_path = self.patch_data.generate_results_for_save(step, 
                                                                               trans_corners, 
                                                                               pd_entire_imgs, 
                                                                               pd_patches_cpu, 
                                                                               gt_batches_cpu)

        return final_board, img_save_path
    
    # 保存高斯的PLY文件
    @torch.no_grad()
    def save_gs_ply(self, step):
        save_path = os.path.join(Path(self.patch_data.save_path), Path("results_{}.ply".format(step)))
        self.model.save_ply(save_path)

    # 生成重建的评估结果
    # list_patches: 长度为N的list, 尺寸 N * [N, 3, H, W]
    # gt_patch: 真值patch, 尺寸 [N, 3, H, W]
    @torch.no_grad()
    def generate_eval_results(self, list_patches, gt_patch, list_se3, gt_se3):
        # 生成patch的渲染质量结果
        psnr_score,  ssim_score, lpips_score = self.eval_tool.eval_render(list_patches, gt_patch)
        # 生成刚体变换的评估结果
        pd_theta = torch.stack([cur_se3[:, 2:] for cur_se3 in list_se3], dim=0)
        # [N, B, 2, 2]
        rot_pd = Patch_Func.so2_to_SO2(pd_theta).to(self.device)
        # [N, B, 2, 2]
        rot_gt = Patch_Func.so2_to_SO2(gt_se3[:, 2:])[None].repeat(len(list_se3), 1, 1, 1).to(self.device)
        # [N, B, 2]
        trans_pd = torch.stack([cur_se3[:, :2] for cur_se3 in list_se3], dim=0).to(self.device)
        # [N, B, 2]
        trans_gt = gt_se3[:, :2][None].repeat(len(list_se3), 1, 1).to(self.device)
        # 评估刚体运动性能
        ate_score, rot_score = self.eval_tool.eval_rigid(rot_pd, trans_pd, rot_gt, trans_gt)
        
        assert len(psnr_score) == len(ssim_score) == len(lpips_score) == len(ate_score) == len(rot_score)
        # 添加数据进表格
        for ii in range(len(psnr_score)):
            if (ii == (len(psnr_score) - 1)):
                cur_step = "AVE"
            else:
                cur_step = self.save_step * ii

            self.eval_tool.show_table.add_row([cur_step, 
                                               f"{psnr_score[ii]:.6f}", 
                                               f"{ssim_score[ii]:.6f}", 
                                               f"{lpips_score[ii]:.6f}", 
                                               f"{rot_score[ii]:.6f}", 
                                               f"{ate_score[ii]:.6f}"])

        print("\n", self.eval_tool.show_table)

        logging.info("Training Finish ... ")

if __name__ == "__main__":
    # 配置log信息
    Log_config()
    # 读取参数
    parser = argparse.ArgumentParser()
    # 指定配置文件
    # 三种类型："3DGS", "NeRF", "BARF", "ANGS"
    cur_type = "ANGS"
    parser.add_argument("--config", type=str, 
                        default="A_config_files/{}.yaml".format(cur_type))
    # 开启tensorboard
    parser.add_argument('--tensorboard', action='store_true',
                        help='use tensorboard tools to show training results')
    args = parser.parse_args()
    # 读取配置
    config_info = Load_config(args)
    # 生成系统参数
    sys_param = config_info.system_info
    # 设置进程名字
    setproctitle.setproctitle("GaoYu_{}".format(sys_param["exp_name"]))
    # 固定随机数
    torch.manual_seed(sys_param["seed"])
    np.random.seed(sys_param["seed"])
    random.seed(sys_param["seed"])
    # 打印所有的配置参数
    logging.info("System Parameters:\n {}".format(sys_param))
    # 初始化引擎
    align_exp = Alignment_Engine(sys_param)
    # 启动函数
    align_exp.forward()