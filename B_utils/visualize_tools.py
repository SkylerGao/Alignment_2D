import torch
import numpy as np

import matplotlib.pyplot as plt

from matplotlib.patches import Ellipse

class Visualize_Tools():
    def __init__(self, system_info, img_h, img_w):
        self.system_info = system_info
        self.patch_h = self.system_info['patch_h']
        self.patch_w = self.system_info['patch_w']
        # 设备
        self.device = self.system_info['device']
        # 图像长宽
        self.img_h, self.img_w = img_h, img_w
        # 初始化画布
        self.fig, self.ax = self.init_2D_figure(img_h, img_w)

    def init_2D_figure(self, img_h, img_w):
        fig, ax = plt.subplots(figsize=(8, 6), dpi=100)  # 8*100=800 像素, 6*100=600 像素
        ax.set_title("{} x {} Resolution".format(img_w, img_h))
        ax.set_aspect('equal', 'box')
        return fig, ax

    # 专用函数绘图测试代码
    def vis_gaussian_pos_with_info(self, gs_pos, gs_infos):
        plt.xlim(-1., 1.)
        plt.ylim(-1., 1.)
        gs_cls = gs_infos[:, :, 0].sum(dim=-1)
        gs_cls0_mask = gs_cls == 0 # 孤点
        gs_cls1_mask = gs_cls == 1 # 单张图点
        gs_cls2_mask = gs_cls > 1  # 共视域点
        # [N, patch_numb]
        pad_gs_mask = gs_infos[:, :, 2][:, 0] > 0
        colors = torch.zeros([gs_pos.shape[0], 3])
        colors[gs_cls0_mask] = torch.tensor([[150., 150., 150.]])
        colors[gs_cls1_mask] = torch.tensor([[255., 128., 0.]])
        colors[gs_cls2_mask] = torch.tensor([[255., 105., 180.]])
        colors[pad_gs_mask] = torch.tensor([[255., 0., 0.]])
        colors = (colors / 255.).cpu().numpy()
        gs_pos_np = gs_pos.cpu().numpy()
        # 绘制高斯点
        self.ax.scatter(gs_pos_np[:, 0], gs_pos_np[:, 1], c=colors, s=1)
        plt.show()

    # 专用函数绘图测试代码
    def vis_gaussian_pos_with_new_data(self, new_pos, new_cls, new_in_tiles, new_pad):
        plt.xlim(-1., 1.)
        plt.ylim(-1., 1.)
        gs_cls1_mask = new_cls == 1 # 单张图点
        gs_cls2_mask = new_cls > 1  # 共视域点
        # [N, patch_numb]
        pad_gs_mask = new_pad > 0
        colors = torch.zeros([new_pos.shape[0], 3])
        colors[gs_cls1_mask] = torch.tensor([[255., 128., 0.]])
        colors[gs_cls2_mask] = torch.tensor([[255., 105., 180.]])
        colors[pad_gs_mask] = torch.tensor([[255., 0., 0.]])
        colors = (colors / 255.).cpu().numpy()
        gs_pos_np = new_pos.cpu().numpy()
        # 绘制高斯点
        self.ax.scatter(gs_pos_np[:, 0], gs_pos_np[:, 1], c=colors, s=1)
        plt.show()

    # 专用函数绘图测试代码
    def vis_gaussian_pos_with_cat_tiles(self, gs_in_patch, cat_id_in_tiles, pad_block_numb):
        # 选第0个patch可视化
        choice_patch = 0
        choice_tile = 255
        gs_pos = gs_in_patch[choice_patch, ...]
        colors = torch.zeros([gs_pos.shape[0], 3])

        mask = cat_id_in_tiles[choice_patch, choice_tile] > 0
        useful_gs_id = cat_id_in_tiles[choice_patch, choice_tile][mask]
        colors[useful_gs_id] = torch.tensor([[255., 0., 0.]])
        # tile_gs_mask = ava_mask[useful_gs_id]
        # colors[ava_mask] = torch.tensor([[255., 128., 0.]])
        # # colors[ava_mask.cpu()][tile_gs_mask.cpu()] = torch.tensor([[255., 0., 0.]])
        
        colors = (colors / 255.).cpu().numpy()
        gs_pos_np = gs_pos.cpu().numpy()
        # 绘制高斯点
        self.ax.scatter(gs_pos_np[:, 0], gs_pos_np[:, 1], c=colors, s=1)

        # 添加网格
        grid_x = np.concatenate([np.arange(0 - pad_block_numb*16, self.patch_w + 1 + pad_block_numb*16, 16), np.array([self.patch_w])], axis=0)
        grid_y = np.concatenate([np.arange(0 - pad_block_numb*16, self.patch_h + 1 + pad_block_numb*16, 16), np.array([self.patch_h])], axis=0)
        self.ax.set_xticks(grid_x)
        self.ax.set_yticks(grid_y)
        self.ax.grid(True, color="blue", linewidth=1.0, linestyle="--", alpha=0.5)

        plt.show()

    def vis_gaussian_pos_pix(self, gs_pos, color='r'):
        # plt.xlim(0., self.patch_w)
        # plt.ylim(0., self.patch_h)
        gs_pos_np = gs_pos.cpu().numpy()
        # 绘制高斯点
        self.ax.scatter(gs_pos_np[:, 0], gs_pos_np[:, 1], c=color, s=1)
        plt.show()
    
    # gs_pos: [N, 2]
    # choice_tile: [max_pts_numb]
    def vis_gaussian_mask_pos(self, gs_pos, choice_tile):
        plt.xlim(0., self.patch_w)
        plt.ylim(self.patch_h, 0.)

        gs_pos_np = gs_pos.reshape(-1, 2).cpu().numpy()
        color = np.zeros([gs_pos_np.shape[0], 3])
        size_pts = np.ones([gs_pos_np.shape[0], 1])
        
        ava_mask = choice_tile >=0
        choice_tile = choice_tile[ava_mask]
        color[choice_tile] = np.full_like([color[choice_tile]], [1, 0, 0])
        size_pts[choice_tile] = np.full_like([size_pts[choice_tile]], 5)

        # 绘制高斯点
        self.ax.scatter(gs_pos_np[:, 0], gs_pos_np[:, 1], c=color, s=size_pts)

        # 添加网格
        self.ax.set_xticks(np.arange(0, self.patch_w + 1, 16))
        self.ax.set_yticks(np.arange(0, self.patch_h + 1, 16))
        self.ax.grid(True, color="blue", linewidth=1.0, linestyle="--", alpha=0.5)

        plt.show()

    # 可视化高斯的2D椭球信息
    # 输入是tensor, [N, 2] 和 [N, 3]
    def vis_gaussian_ball(self, gs_pos, gs_cov, n_std=2.0):
        gs_pos_np = gs_pos.cpu().numpy()
        # 构建协方差矩阵 [N, 2, 2]
        cov_mat = torch.zeros([gs_pos.shape[0], 2, 2], device=self.device)
        cov_mat[:, 0, 0] = gs_cov[:, 0]
        cov_mat[:, 1, 1] = gs_cov[:, 2]
        cov_mat[:, 0, 1] = gs_cov[:, 1]
        cov_mat[:, 1, 0] = gs_cov[:, 1]
        # 特征分解，特征值和特征向量，得到椭圆方向和轴长
        # eigvals, eigvecs: [N, 2], [N, 2, 2]
        eigvals, eigvecs = torch.linalg.eigh(cov_mat)
        # 降序排列（保证第一个是最大特征值）
        order = torch.argsort(eigvals, descending=True)
        # torch.gather 按照排序重排
        igvals = torch.gather(eigvals, 1, order)
        # 对应重排 eigvecs (这里要用高级索引)
        batch_idx = torch.arange(gs_cov.shape[0])[:, None]
        eigvecs = eigvecs[batch_idx, :, order]
        # 角度 [N]
        theta = torch.rad2deg(torch.atan2(eigvecs[:,1,0], eigvecs[:,0,0]))
        # 半轴长 [N,2]
        widths_heights = 2 * n_std * torch.sqrt(eigvals)
        
        widths_heights = widths_heights.cpu().numpy()
        theta = theta.cpu().numpy()

        # 注意：matplotlib Ellipse 不支持批量，只能 add_patch 一次次添加
        for m, (w, h), t in zip(gs_pos_np, widths_heights, theta):
            ellipse = Ellipse(xy=m, width=w, height=h, angle=t, fill=False)
            self.ax.add_patch(ellipse)
        
        plt.show()


