import torch
import logging


import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from B_utils import Patch_Func
from B_utils import Visualize_Tools
from matplotlib.patches import Circle

from .cuda.angs_model.cuda_setup import ANGS_cuda_tools

class ANGS_Model(nn.Module):
    def __init__(self, system_info, img_h, img_w):
        self.system_info = system_info
        logging.info('Creating Anchor Gaussian Model...')
        super(ANGS_Model, self).__init__()
        self.system_info = system_info
        self.device = self.system_info['device']
        # 读取patch的信息
        self.patch_numb = self.system_info['patch_numb']
        self.p_h = self.system_info['patch_h']
        self.p_w = self.system_info['patch_w']
        self.img_h = img_h
        self.img_w = img_w
        # 读取高斯球的配置信息
        self.gs_numb = self.system_info['gs_numb']
        self.bg_rgb = torch.tensor(self.system_info['bg_color'], device=self.device)
        # 间隔多少轮合并/分裂高斯球信息
        self.update_step = self.system_info['update_step']
        self.grad_t = self.system_info['grad_t']
        self.radii_t = self.system_info['radii_t']
        self.opa_t = self.system_info['opa_t']
        self.den_step = self.system_info['density_step']
        # 初始化tiles的水平和垂直标尺
        # 16: 是BLOCK的尺寸，不能修改
        self.block_x = 16
        self.block_y = 16
        self.numb_pad = 0
        self.tr_x, self.tr_y, self.tiles_center = self.init_tiles_rulers(self.p_h, self.p_w, self.block_x, self.block_y)
        self.numb_tiles_x, self.numb_tiles_y = self.tr_x.shape[0] - 1, self.tr_y.shape[0] - 1
        # patch的像素阵列
        # self.patch_grids, self.rebuild_patch_grids = self.init_patch_pix_grids(self.p_h, self.p_w, self.patch_numb)
        # [B, H, W, 2], [B, H, W]
        self.patch_grids, self.tiles_grids = self.init_patch_pix_grids(self.p_h, self.p_w, self.patch_numb)
        # 注册可学习参数
        self.register_params()
        # 可视化工具
        self.vis_tool = Visualize_Tools(self.system_info, self.img_h, self.img_w)
        # 是否使用真值位姿，不进行位姿学习
        self.use_gt_pose = True

    # 前向计算，输入是[-1, 1]的归一化图像坐标
    # 输入坐标格式: [B, H, W, 2]
    # step_r 是统一格式需求
    # proj_patch_pix：将图像像素投影回patch图像
    def forward(self, xy, se2_tt, se2_rr, step_r=None, gt_noise=None):
        # 获取数据尺寸
        cur_batch, cur_h, cur_w = xy.shape[0], xy.shape[1], xy.shape[2]

        # 如果用真值，就直接变换
        if self.use_gt_pose:
            # trans_patch = Patch_Func.warp_grid_rigid(xy, self.gt_noise.to(self.device))
            # 将初始化的高斯点(图像坐标系)投影回patch坐标系
            gs_in_patch = Patch_Func.proj_pix_norm_img2patch(self.gs_position[None].to(self.device), 
                                                                gt_noise.to(self.device), 
                                                                self.p_h, self.p_w, 
                                                                self.img_h, self.img_w)
        else:
            # [B, 3]
            cur_se2_param = torch.cat([se2_tt, se2_rr], dim=-1)
            # 将归一化图像像素投影回patch的标准像素，ANGS会用到判定锚点
            gs_in_patch = Patch_Func.proj_pix_norm_img2patch(self.gs_position[None].to(self.device), 
                                                                cur_se2_param.to(self.device), 
                                                                self.p_h, self.p_w, 
                                                                self.img_h, self.img_w)
            
        # 初始化CUDA需要的阵列数据 grids 和 blocks
        self.init_GPU_grids_and_blocks(self.img_h, self.img_w, cur_batch)
        # 初始化thread和blocks 的裁剪区域
        self.clip_GPU_for_workers(self.p_h, self.p_w, cur_batch)
        # 对高斯点进行分类和定位
        # proj_gs_pix: 将高斯点投影回每个patch下的坐标 [patch_numb, gs_numb, 2]
        # cur_cls: 每个高斯点的分类信息, 0是无用点, 1是孤点, 2是共视域点 [gs_numb]
        # cur_loc_in_tiles: 每个高斯点在每个patch中占据的tilesID [gs_numb, patch_numb]
        # cur_pad_gs: 当前的高斯点是不是在pad中的高斯点, 0表示否, 1表示是 [gs_numb, patch_numb]
        cur_cls, cur_loc_in_tiles, cur_pad_gs = self.gs_classification_and_location(gs_in_patch, pad_block_numb=self.numb_pad, vis=False)
        
        # 根据前面的结果选择哪些高斯点需要学习，并生成需要学习的数据
        # new_cls: 淘汰掉类别 0 的点之后，剩下的高斯点的类别信息 [X]
        # new_in_tiles: 淘汰掉类别 0 的点之后，剩下的高斯点在每个patch中占据的tilesID, 注意，这个中包含pad里的高斯点 [X, 5]
        # new_pad: 淘汰掉类别 0 的点之后，剩下的高斯点在是否在某个patch中是pad, 0否1是 [X, 5]
        # ava_gs: 淘汰掉类别 0 的点之后，剩下的在patch坐标系下的高斯点位置 [5, X, 2]
        # ava_ids: 淘汰掉类别 0 的点之后，剩下的高斯点的编号ID [X]
        # ava_opa: 淘汰掉类别 0 的点之后，剩下的高斯点的透明度信息 [X, 1]
        # ava_rgb: 淘汰掉类别 0 的点之后，剩下的高斯点的颜色信息 [X, 3]
        # ava_conic: 淘汰掉类别 0 的点之后，剩下的高斯点的协方差信息 [X, 3]
        new_cls, new_in_tiles, self.ava_gs, ava_ids, ava_opa, ava_rgb, ava_conic = self.choose_gs_for_learn(cur_cls, 
                                                                                                            cur_loc_in_tiles, 
                                                                                                            cur_pad_gs, 
                                                                                                            gs_in_patch,
                                                                                                            vis=False)
        # 统计图像中每个tiles对应的高斯球数量
        # gs_numb_in_tiles: 每个patch中每个tiles中保存的高斯点数量 [5, (16 + 2*pad_numb)*(16 + 2*pad_numb)]
        gs_numb_in_tiles = self.statistic_gs_in_each_tiles(new_in_tiles, pad_block_numb=self.numb_pad)
        # 为每个tiles统计高斯点的ID
        # gs_id_in_tiles: 每个patch中，每个tile包含的高斯ID [5, (16 + 2*pad_numb)*(16 + 2*pad_numb), max_numb]
        gs_id_in_tiles = self.statistic_id_for_tiles(gs_numb_in_tiles, new_in_tiles, ava_ids, pad_block_numb=self.numb_pad)
        # 为每个tile合并周围tiles的信息
        concat_gs_id_in_tiles = self.concat_id_for_tiles(gs_id_in_tiles, pad_block_numb=self.numb_pad, vis=False)

        # # 对上面获得的ID进行排序，原则是距离tiles中心点的距离，从小到大 [patch_numb, tiles_numb, max_numb]
        # sorted_id_in_tiles = self.sort_id_for_tiles(concat_gs_id_in_tiles, ava_gs, self.tiles_center)
        # # print("\n", sorted_id_in_tiles[0, 0], "000000")
        # # 将高斯的ID扩散到每一颗像素上面，为每个像素分配渲染需要的高斯点
        # gs_ids_in_pix = self.broadcast_id_to_pixels(self.patch_grids, sorted_id_in_tiles)

        # 对每个像素
        gs_ids_in_pix = self.sort_id_for_pixels(self.patch_grids.reshape(cur_batch, -1, 2), 
                                                self.tiles_grids.reshape(cur_batch, -1, 2),
                                                concat_gs_id_in_tiles, 
                                                self.ava_gs)

        # 前向计算过程
        # out_rgbs: [B*H*W, 3]
        # out_gs_id: [B, H*W, GS_BUFFER]
        # self.rebuild_patch_grids: [B, tiles_numb, block_numb, 2]
        # out_block_rgbs: [B, N_patch, block_y*block_x, 2]
        out_rgbs = Custom_Workflow.apply(self.patch_grids,
                                         gs_ids_in_pix,
                                         new_cls,
                                         self.ava_gs,
                                         ava_opa,
                                         ava_rgb,
                                         ava_conic,
                                         self.bg_rgb,
                                         self.img_h, self.img_w)
        
        # out_rgbs = self.rebuild_out_to_images(out_block_rgbs)

        # 调整尺寸
        out_rgbs_reshape = out_rgbs.reshape(cur_batch, cur_h, cur_w, 3).permute(0, 3, 1, 2)
        # out_rgbs_reshape = out_rgbs.permute(0, 3, 1, 2)
        
        # 约束范围
        final_rgbs = torch.sigmoid(out_rgbs_reshape)

        # [B, 3]
        return final_rgbs

    # 创建合并特征出RGB的mlp网络
    def register_params(self):
        # 初始化高斯锚点位置
        xy_base = self.init_gs(self.gs_numb ,self.img_h, self.img_w)
        opacity_base = torch.ones([self.gs_numb, 1]) * 0.1
        rgb_base = torch.ones([self.gs_numb, 3]) * 0.1
        # 2D空间协
        # 方差矩阵的三个元素
        covariance = torch.ones([self.gs_numb, 3]) * 0.1

        self.register_parameter(name="gs_position", param=nn.Parameter(xy_base.to(self.device), requires_grad=False))
        self.register_parameter(name="gs_opacity", param=nn.Parameter(opacity_base.to(self.device), requires_grad=True))
        self.register_parameter(name="gs_color", param=nn.Parameter(rgb_base.to(self.device), requires_grad=True))
        self.register_parameter(name="gs_covariance", param=nn.Parameter(covariance.to(self.device), requires_grad=True))

    # 高斯点初始化函数
    def init_gs(self, anchor_numbs, img_h, img_w):
        # 锚点位置
        anchor_base = (torch.rand([anchor_numbs, 2]) - 0.5) * 2
        img_radio = img_h / img_w
        # 高比长大
        if (img_radio > 1.):
            anchor_x = anchor_base[:,:1] / img_radio
            anchor_y = anchor_base[:,1:]
        # 长比高大
        else:
            anchor_x = anchor_base[:,:1]
            anchor_y = anchor_base[:,1:] * img_radio
        # 高斯点位置
        anchor_xy = torch.cat([anchor_x, anchor_y], dim=-1).clamp(-1., 1.)

        # print(anchor_xy, "mmmm")
        # anchor_xy = torch.tensor([[0.22395833, 0.25104167]], device=self.device)

        return anchor_xy
    
    # 图像tile评估尺生成函数
    def init_tiles_rulers(self, p_h, p_w, block_x, block_y):        
        ########### 计算tiles中心
        # 标准tiles的数量（图像如果分辨率不能整除，就有不标准的tiles产生）
        tiles_std_nx = int(p_w // block_x)
        tiles_std_ny = int(p_h // block_y)
        # 标准尺寸的锚点
        tile_x = torch.arange(0, p_w, block_x, dtype=torch.float32)
        tile_y = torch.arange(0, p_h, block_y, dtype=torch.float32)
        last_cx = torch.tensor([tile_x[-1] + (p_w - tile_x[-1]) // 2])
        last_cy = torch.tensor([tile_y[-1] + (p_h - tile_y[-1]) // 2])
        # # 合并中心锚点
        tile_cx = torch.cat([tile_x[:tiles_std_nx] + block_x//2, last_cx], dim=-1)
        tile_cy = torch.cat([tile_y[:tiles_std_ny] + block_y//2, last_cy], dim=-1)
        # 坐标
        tiles_grids_x, tiles_grids_y = torch.meshgrid(tile_cx, tile_cy, indexing='xy')
        tiles_xy = torch.stack([tiles_grids_x.reshape(-1), tiles_grids_y.reshape(-1)], dim=1)
        # 复制指定份数
        b_tiles_xy =  tiles_xy[None, ...].repeat(self.patch_numb, 1, 1)
        # 标尺需要添加最后一个维度
        tile_ruler_x = torch.cat([tile_x, torch.tensor([self.p_w], dtype=torch.float32)], axis=-1)
        tile_ruler_y = torch.cat([tile_y, torch.tensor([self.p_h], dtype=torch.float32)], axis=-1)
        # 图像坐标系中间区域的索引
        return tile_ruler_x, tile_ruler_y, b_tiles_xy

    # 初始patch的标准像素网格
    # b_xy_grids: 标准输出，正常的图像阵列 [b, h, w, 2]
    # rebuild_xy_grids: 将每个 patch 坐标按顺序排列成一个大图 [B, N_patch, block_y*block_x, 2]
    def init_patch_pix_grids(self, p_h, p_w, patch_numb, block_x=16, block_y=16):
        # 标准像素阵列
        x_range = torch.arange(0, p_w, dtype=torch.float32, device=self.device)
        y_range = torch.arange(0, p_h, dtype=torch.float32, device=self.device)
        x_grids, y_grids = torch.meshgrid(x_range, y_range, indexing='xy')
        xy_grids = torch.stack([x_grids, y_grids], dim=-1).float()
        b_xy_grids = xy_grids[None, ...].repeat(patch_numb, 1, 1, 1)
        # 为每个像素生成tile ID
        # 每行 / 每列的 tile 数
        tiles_per_row = (p_w + block_x - 1) // block_x
        tiles_per_col = (p_h + block_y - 1) // block_y        
        
        tile_y = (y_grids // block_y).to(torch.int32)  # (p_h, p_w)
        tile_x = (x_grids // block_x).to(torch.int32) 
        tile_ids = tile_y * tiles_per_row + tile_x  # (p_h, p_w)
        
        b_tile_ids = tile_ids[None, ...].repeat(patch_numb, 1, 1)  # (patch_numb, p_h, p_w)

        # # 调整patch坐标的像素阵列
        # # 补充pad，变成block的最小整数倍
        # add_pad_h = ((p_h + block_y) // block_y) * block_y
        # add_pad_w = ((p_w + block_x) // block_x) * block_x
        # # 生成阵列
        # x_range_pad = torch.arange(0, add_pad_w, device=self.device)
        # y_range_pad = torch.arange(0, add_pad_h, device=self.device)
        # x_grids_pad, y_grids_pad = torch.meshgrid(x_range_pad, y_range_pad, indexing='xy')
        # xy_grids_pad = torch.stack([x_grids_pad, y_grids_pad], dim=0).float()
        # # 把每个 patch 切出来，注意 unfold 是滑动窗口
        # # .unfold(1, block_y, block_y): 按行切
        # # .unfold(2, block_x, block_x): 按列切
        # clip_patches = xy_grids_pad.unfold(1, block_y, block_y).unfold(2, block_x, block_x)
        # # 形状: [2, n_patch_y, n_patch_x, block_y, block_x]
        # # 调整顺序，得到 [n_patch_y, n_patch_x, block_y*block_x, 2]
        # clip_patches = clip_patches.permute(1, 2, 3, 4, 0).reshape(-1, block_y * block_x, 2)
        # # 扩展 batch 维度
        # rebuild_xy_grids = clip_patches.unsqueeze(0).repeat(patch_numb, 1, 1, 1)  # [B, N_patch, block_y*block_x, 2]
        # target_shape = rebuild_xy_grids.shape
        # # 将超过边界的坐标设为负数
        # mask_x = rebuild_xy_grids[..., 0].reshape(-1) >= p_w
        # mask_y = rebuild_xy_grids[..., 1].reshape(-1) >= p_h
        # final_mask = mask_x | mask_y
        # rebuild_xy_grids.reshape(-1, 2)[final_mask] = -1.
        # rebuild_xy_grids = rebuild_xy_grids.reshape(target_shape)

        return b_xy_grids, b_tile_ids #, rebuild_xy_grids
    
    # 约束协方差矩阵
    def cholesky_cov(self, gs_covariance):
        # 通过 softplus 保证对角线 > 0
        a = F.softplus(gs_covariance[:, 0]) + 1e-6
        b = gs_covariance[:, 1]
        c = F.softplus(gs_covariance[:, 2]) + 1e-6
        sigma_xx = a * a
        sigma_xy = a * b
        sigma_yy = b * b + c * c

        return torch.stack([sigma_xx, sigma_xy, sigma_yy], dim=1)

    # 初始化CUDA需要的阵列数据 grids 和 blocks
    def init_GPU_grids_and_blocks(self, img_h, img_w, batch):
        ANGS_cuda_tools.init_GPU_grids_and_blocks(img_h, img_w, batch)

    # 裁剪工作区域，生成thread和block的约束区域
    def clip_GPU_for_workers(self, img_h, img_w, batch):
        ANGS_cuda_tools.clip_GPU_for_workers(img_h, img_w, batch)

    # 对所有高斯点进行分类，并且在tiles里进行定位
    def gs_classification_and_location(self, proj_gs_pix, pad_block_numb=1, vis=False):
        # 初始化高斯的信息容器
        # 信息维度：[当前高斯点的分类(维度1) | 当前触碰patch的tile编号(维度2) | 是否是pad下的高斯(维度3)]
        gs_infos = torch.ones([self.gs_numb, self.patch_numb, 3], dtype=torch.int32, device=self.device)*(-1)
        # 添加pad进上下tile标尺，拓展维度
        pad_st_x = torch.arange((-1) * self.block_x * pad_block_numb, 0., self.block_x, dtype=torch.float32)
        pad_st_y = torch.arange((-1) * self.block_y * pad_block_numb, 0., self.block_y, dtype=torch.float32)
        pad_ed_x = torch.arange((self.tr_x[-1] + self.block_x), (self.tr_x[-1] + self.block_x * (pad_block_numb + 1)), self.block_x, dtype=torch.float32)
        pad_ed_y = torch.arange((self.tr_y[-1] + self.block_y), (self.tr_y[-1] + self.block_y * (pad_block_numb + 1)), self.block_y, dtype=torch.float32)
        # 合并
        tr_x_pad = torch.cat([pad_st_x, self.tr_x, pad_ed_x], dim=0)
        tr_y_pad = torch.cat([pad_st_y, self.tr_y, pad_ed_y], dim=0)
        # print(tr_x_pad)
        # print(tr_y_pad)
        # exit()
        # 筛选高斯点, 对其进行分类, 隶属tiles计算
        ANGS_cuda_tools.gaussian_classification(proj_gs_pix,
                                                tr_x_pad, tr_y_pad, 
                                                self.p_h, self.p_w, 
                                                self.gs_numb,
                                                gs_infos)

        # print(gs_infos)
        # exit()
        if vis:
            self.vis_tool.vis_gaussian_pos_with_info(self.gs_position.detach(), gs_infos)
            exit()
        # exit()
        # 整理高斯点的信息
        # gs_cls: 高斯点的分类 [self.gs_numb], 0是孤点，1是单视角，2是多视角
        gs_cls = gs_infos[:, :, 0].sum(dim=-1)
        # gs_in_tiles: 高斯点在每个patch中的tile_ID [self.gs_numb, patch_numb]
        gs_in_tiles = gs_infos[:, :, 1]
        # gs_in_pad: 当前高斯点是否是pad中的高斯点, 0否1是 [self.gs_numb, patch_numb]
        gs_in_pad = gs_infos[:, :, 2]

        return gs_cls, gs_in_tiles, gs_in_pad

    # 处理高斯点，并处理相应的学习数据
    def choose_gs_for_learn(self, gs_cls, gs_in_tiles, gs_pad_flag, proj_gs_pix, vis=False):
        # 可用高斯一个是有类别信息的，还有一个是在pad里的
        choice_to_show = 0
        self.pad_mask = gs_pad_flag[:, choice_to_show] > 0
        self.cls_mask = gs_cls > 0.
        self.ava_mask = self.cls_mask | self.pad_mask
        ava_gs = proj_gs_pix[:,self.ava_mask,:]
        ava_numb = ava_gs.shape[1]
        # 给定每个高斯点的ID索引
        ava_ids = torch.arange(0, ava_numb, dtype=torch.int32, device=self.device)
        # 映射计算逻辑 [0, 1]
        ava_opa = torch.sigmoid(self.gs_opacity[self.ava_mask])
        ava_rgb = self.gs_color[self.ava_mask]
        # 对称 + 半正定约束
        ava_conic = self.cholesky_cov(self.gs_covariance[self.ava_mask])
        # 筛选后的高斯
        new_cls = gs_cls[self.ava_mask]
        new_in_tiles = gs_in_tiles[self.ava_mask]
        new_pad = gs_pad_flag[self.ava_mask]
        
        if vis:
            self.vis_tool.vis_gaussian_pos_with_new_data(self.gs_position.detach()[self.ava_mask], 
                                                         new_cls,
                                                         new_in_tiles,
                                                         new_pad[:, choice_to_show])
            exit()

        return new_cls, new_in_tiles, ava_gs, ava_ids, ava_opa, ava_rgb, ava_conic

    # 对高斯点的ID进行统计，计算出每张patch，每个tiles覆盖多少个高斯点
    # gs_in_tiles: [N, patch_numb]
    def statistic_gs_in_each_tiles(self, gs_in_tiles, pad_block_numb=1):
        numb_tiles = (self.numb_tiles_y + 2 * pad_block_numb) * (self.numb_tiles_x + 2 * pad_block_numb)
        # [5, H*W]
        gs_numb_in_tiles = torch.zeros([self.patch_numb, numb_tiles], dtype=torch.int32, device=self.device)
        # 将高斯点对应的图像ID转换到tiles_ID
        ANGS_cuda_tools.gaussian_statistic_numb_for_tiles(gs_in_tiles.to(torch.int32), gs_numb_in_tiles)

        return gs_numb_in_tiles

    # 对高斯点的ID进行统计，计算出每张patch，每个tiles覆盖的高斯点ID是多少
    # gs_numb_in_tiles: [patch, tiles_numb]
    # gs_in_tiles: [N, 5] 每个高斯点所属的patch
    # gs_ids: [N]
    # gs_proj_pos: [N, 2]
    # gs_id_in_tile: [patch_numb, tiles_numb, max_numb]
    def statistic_id_for_tiles(self, gs_numb_in_tiles, gs_in_tiles, gs_ids, pad_block_numb=1):
        # 统计数量里面, tiles里最多的高斯球有多少个
        max_numb = gs_numb_in_tiles.max()
        # 重新整合tiles的数量，加上pad
        numb_tiles = (self.numb_tiles_y + 2 * pad_block_numb) * (self.numb_tiles_x + 2 * pad_block_numb)
        # 初始化ID的容器 [patch_numb, tiles_numb, max_numb]
        gs_id_in_tile = torch.ones([self.patch_numb, numb_tiles, max_numb], dtype=torch.int32, device=self.device)*(-1)
        # 为每个tile按距离统计高斯点的ID, 并且按距离tile中心的距离排序
        ANGS_cuda_tools.gaussian_statistic_id_for_tiles(gs_in_tiles.to(torch.int32), 
                                                        gs_ids.to(torch.int32),
                                                        gs_id_in_tile)
        # mask = gs_id_in_tile[0, 100, :] > 0
        # idx_mask = gs_id_in_tile[0, 100, :][mask]
        # self.vis_tool.vis_gaussian_pos(ava_gs.detach(), color='b')
        # self.vis_tool.vis_gaussian_pos(ava_gs.detach()[idx_mask], color='r')
        # plt.show()

        return gs_id_in_tile

    # 对高斯点的ID进行排序，按距离tiles的中点距离从小到大
    # gs_id_in_tiles: [patch, tiles_numb, max_numb]
    # gs_in_tiles: [N, 5] 每个高斯点所属的patch
    # gs_proj_pos: [N, 2]
    # tiles_center: [patch, tiles_numb, 2]
    def sort_id_for_tiles(self, gs_id_in_tiles, gs_proj_pos, tiles_center):
        # 统计数量里面, tiles里最多的高斯球有多少个
        max_numb = gs_id_in_tiles.shape[-1]
        # 统计每个tiles中高斯点的ID
        ids_in_tiles = torch.ones([self.patch_numb, self.numb_tiles_y*self.numb_tiles_x, max_numb], dtype=torch.int32, device=self.device)*(-1)
        # 统计每个tiles中高斯点距离
        dist_in_tiles = torch.zeros([self.patch_numb, self.numb_tiles_y*self.numb_tiles_x, max_numb], dtype=torch.float32, device=self.device)
        # 为每个tile按距离统计高斯点的ID, 并且按距离tile中心的距离排序
        ANGS_cuda_tools.gaussian_statistic_dist_and_ids(gs_id_in_tiles, gs_proj_pos, tiles_center, ids_in_tiles, dist_in_tiles)
        # 根据距离进行排序
        values, indices = torch.sort(dist_in_tiles, dim=-1, descending=False)
        sorted_ids = torch.gather(ids_in_tiles, dim=-1, index=indices)

        # mask = gs_id_in_tiles[0, 0, :] > 0
        # idx_mask = gs_id_in_tiles[0, 0, :][mask]
        # mask = sorted_ids[0, 0, :] > 0
        # idx_mask = sorted_ids[0, 0, :][mask]
        # self.vis_tool.vis_gaussian_pos_pix(gs_proj_pos.detach(), color='b')
        # self.vis_tool.vis_gaussian_pos_pix(gs_proj_pos.detach().reshape(-1, 2)[idx_mask], color='r')
        # plt.show()

        return sorted_ids

    # 对高斯点的ID进行排序，按对每个像素的中心距离从小到大进行
    # patch_grids: [patch, p_h*p_w, max_numb]
    # gs_id_in_tiles: [patch, pad_tiles_numb]
    # gs_proj_pos: [patch, X, 2]
    def sort_id_for_pixels(self, patch_grids, tiles_grids, gs_id_in_tiles, gs_proj_pos):
        # 统计数量里面, tiles里最多的高斯球有多少个
        max_numb = gs_id_in_tiles.shape[-1]
        # 统计每个tiles中高斯点的ID
        ids_in_pix = torch.ones([self.patch_numb, self.p_h*self.p_w, max_numb], dtype=torch.int32, device=self.device)*(-1)
        # 统计每个tiles中高斯点距离
        dist_in_pix = torch.zeros([self.patch_numb, self.p_h*self.p_w, max_numb], dtype=torch.float32, device=self.device)
        # 为每个tile按距离统计高斯点的ID, 并且按距离tile中心的距离排序
        ANGS_cuda_tools.gaussian_statistic_dist_and_ids_for_pixels(gs_id_in_tiles, 
                                                                   gs_proj_pos, 
                                                                   patch_grids, 
                                                                   tiles_grids, 
                                                                   ids_in_pix, 
                                                                   dist_in_pix)
        
        # 根据距离进行排序
        values, indices = torch.sort(dist_in_pix, dim=-1, descending=False)
        sorted_ids = torch.gather(ids_in_pix, dim=-1, index=indices)



        mask = gs_id_in_tiles[0, 0, :] > 0
        idx_mask = gs_id_in_tiles[0, 0, :][mask]
        mask = sorted_ids[0, 0, :] > 0
        idx_mask = sorted_ids[0, 0, :][mask]
        self.vis_tool.vis_gaussian_pos_pix(gs_proj_pos.detach()[0], color='b')
        self.vis_tool.vis_gaussian_pos_pix(gs_proj_pos.detach()[0].reshape(-1, 2)[idx_mask], color='r')
        plt.show()

        return sorted_ids
        
    # 根据pad为每个tiles合并ID
    # numb_pad 统计方式是tile周围的8邻域tiles中的高斯点
    # 注意，这个pad必须和前面计算时候使用的pad数值相同
    def concat_id_for_tiles(self, gs_id_in_tiles, pad_block_numb=1, vis=False):
        cur_patch, max_numb = gs_id_in_tiles.shape[0], gs_id_in_tiles.shape[2]
        tiles_numb = self.numb_tiles_x * self.numb_tiles_y
        # 把周围pad的高斯点也需要计算在内
        pad_max_numb = max_numb * (2 * pad_block_numb + 1) ** 2
        cat_id_in_tiles = torch.ones([cur_patch, tiles_numb, pad_max_numb], dtype=torch.int32, device=self.device)*(-1)

        ANGS_cuda_tools.gaussian_cat_id_for_tiles(pad_block_numb,
                                                    self.numb_tiles_x, 
                                                    self.numb_tiles_y, 
                                                    self.tr_x, self.tr_y, 
                                                    gs_id_in_tiles, 
                                                    cat_id_in_tiles)
        if vis:
            self.vis_tool.vis_gaussian_pos_with_cat_tiles(self.ava_gs.detach(), 
                                                          self.cls_mask, 
                                                          self.pad_mask, 
                                                          cat_id_in_tiles, 
                                                          pad_block_numb)
            exit()

        return cat_id_in_tiles
    
    # 将ID扩散到每个像素点上
    def broadcast_id_to_pixels(self, patch_grids, sorted_id_in_tiles):
        cur_patch, max_numb = sorted_id_in_tiles.shape[0], sorted_id_in_tiles.shape[2]
        # 初始化每个像素点对应的高斯ID容器 [patch_numb, p_h*p_w, 20]
        gs_ids_in_pix = torch.ones([cur_patch, self.p_h*self.p_w, max_numb], dtype=torch.int32, device=self.device)*(-1)
        # 扩散ID到每颗像素
        ANGS_cuda_tools.broadcast_id_to_pixels(self.numb_tiles_x, 
                                               self.numb_tiles_y, 
                                               self.tr_x, self.tr_y, 
                                               patch_grids.reshape(cur_patch, -1, 2), 
                                               sorted_id_in_tiles, 
                                               gs_ids_in_pix)

        return gs_ids_in_pix

    # 渲染: xy_pix [B, -1, 2]
    def render(self, xy_pix, gs_ids_in_pix):
        gs_ids_in_pix = gs_ids_in_pix.long()
        # 可用 mask 
        ava_mask = gs_ids_in_pix < self.gs_numb
        # 调整格式
        batch_gs_ids_in_pix = gs_ids_in_pix.reshape(-1, 20)
        batch_gs_ids_mask = ava_mask.reshape(-1, 20)
        # 当前像素阵列 [N, 2]
        cur_xy = xy_pix[0]
        
        T = 1.0
        self.final_rgb = 0
        
        for i in range(20):
            cur_gs_idx = batch_gs_ids_in_pix[:, i]  # [N]
            cur_gs_mask = batch_gs_ids_mask[:, i]  # [N]
            # 填入假的数据
            # cur_gs_idx[~cur_gs_mask] = 0 # [N]
            cur_gs_idx_safe = torch.where(cur_gs_mask, cur_gs_idx, torch.zeros_like(cur_gs_idx))
            # 取数据
            cur_gs_pos = self.gs_pos[cur_gs_idx_safe] # [N, 2]
            cur_gs_opa = self.gs_opa[cur_gs_idx_safe] # [N, 1]
            cur_gs_rgb = self.gs_rgb[cur_gs_idx_safe] # [N, 3]
            cur_gs_coc = self.gs_conic[cur_gs_idx_safe] # [N, 3]
            # 水平垂直dx,dy计算
            dist_x = cur_gs_pos[:, :1] - cur_xy[:, :1] # [N, 1]
            dist_y = cur_gs_pos[:, 1:] - cur_xy[:, 1:] # [N, 1]
            # 指数计算
            power = -0.5 * (cur_gs_coc[:,:1] * dist_x * dist_x + cur_gs_coc[:,1:2] * dist_y * dist_y) - cur_gs_coc[:,2:] * dist_x * dist_y
            alpha = cur_gs_opa * torch.exp(power) # [N, 1]
            test_T = T * (1 - alpha)
            cur_pix_rgb = cur_gs_rgb * alpha * T
            # 假数据清零
            cur_pix_rgb[~cur_gs_mask] = 0.
            self.final_rgb += cur_pix_rgb
            T = test_T

        out_color = self.final_rgb + T * self.bg_rgb 
        final_rgbs = torch.sigmoid(out_color)[None]

        return final_rgbs
    
    # 合并或者拆分
    def densify_and_prune(self, optimizer, cur_step):
        # 每次backward完毕统计对应高斯点的梯度信息，为剪裁分裂做准备
        # 更新 self.gs_grad_acc 和 self.gs_statics
        self.add_gs_pos_stats(self.out_gs_id, self.gs_numb)
        # 按照指定间隔更新
        if (cur_step > 0) and (cur_step < self.den_step) and (cur_step % self.update_step == 0):
            logging.info('Updating Gaussian Model...')
            ave_grads = self.gs_grad_acc / self.gs_statics
            # 消除nan
            ave_grads[ave_grads.isnan()] = 0.0
            # 裁剪高斯点
            gs_opa_act = torch.sigmoid(self.gs_opacity)
            optimizer, valid_mask = self.density_and_prune(optimizer, gs_opa_act, self.out_radii, self.opa_t, self.radii_t)
            # 克隆，并且更新优化器和可学习的相关参数
            optimizer = self.densify_and_clone(optimizer, ave_grads[valid_mask], self.out_radii[valid_mask], self.grad_t, self.radii_t)

            # 分别，并且更新优化器和可学习的相关参数
            # optimizer, opt_tensors = self.densify_and_split(optimizer, ave_grads, self.out_radii, self.grad_t, self.radii_t)

            return optimizer
        else:
            return optimizer

    # 统计有效高斯点的梯度信息, 输入是每个像素点对应的高斯ID列表
    # out_gs_id: [5, 62500, 10]
    # gs_numb: [30000]
    def add_gs_pos_stats(self, out_gs_id, gs_numb):
        # 获得哪些高斯点在当前渲染过程中有作用
        ava_mask = (out_gs_id < gs_numb).reshape(-1)
        ava_id = out_gs_id.reshape(-1)[ava_mask].to(torch.long)
        ava_id_unique = torch.unique(ava_id)
        # 进行梯度的累加
        self.gs_grad_acc[ava_id_unique] += torch.norm(self.gs_pos.grad[ava_id_unique], dim=-1)
        # 统计每个点更新的次数
        self.gs_statics[ava_id_unique] += 1

    # 克隆复制
    def densify_and_clone(self, optimizer, ave_grads, gs_radii, grad_threshold, radii_threshold):
        # 尺寸转换
        gs_radii = gs_radii.reshape(-1)
        ave_grads = ave_grads.reshape(-1)
        # 找出大于阈值的梯度位置 [gs_numb]
        selected_pts_mask_g = ave_grads >= grad_threshold
        # 同时这个点还需要满足不要太大，约束尺寸
        selected_pts_mask_r = gs_radii <= radii_threshold
        # 合并mask
        selected_pts_mask = torch.logical_and(selected_pts_mask_g, selected_pts_mask_r)
        # 选出满足条件点的相关信息
        new_gs_pos = self.gs_position[selected_pts_mask]
        new_gs_rgb = self.gs_color[selected_pts_mask]
        new_gs_opa = self.gs_opacity[selected_pts_mask]
        new_gs_conic = self.gs_covariance[selected_pts_mask]
        # 更新优化器
        optimizer, opt_tensors = self.update_optimizer(optimizer, new_gs_pos, new_gs_rgb, new_gs_opa, new_gs_conic)
        # 更新可学习变量
        self.gs_position = opt_tensors["gs_pos"]
        self.gs_opacity = opt_tensors["gs_opa"]
        self.gs_color = opt_tensors["gs_rgb"]
        self.gs_covariance = opt_tensors["gs_covariance"]
        # 清空初始化统计容器，重新统计
        self.gs_numb = self.gs_position.shape[0]
        self.gs_grad_acc = torch.zeros([self.gs_numb], device=self.device)
        self.gs_statics = torch.zeros([self.gs_numb], device=self.device)

        print(self.gs_numb, "kkkkkkk")

        return optimizer

    # 分裂复制
    def densify_and_split(self, optimizer, ave_grads, gs_radii, grad_threshold, radii_threshold):
        padded_grad = torch.zeros((self.gs_numb), device="cuda") 
        # 找出大于阈值的梯度位置 [gs_numb]
        selected_pts_mask_g = ave_grads >= grad_threshold
        # 同时这个点还需要满足不要太大，约束尺寸
        selected_pts_mask_r = gs_radii <= radii_threshold

    # 剪裁空间点，删除多余的高斯
    def density_and_prune(self, optimizer, gs_opa, gs_radii, opacity_threshold, radii_threshold):
        # 尺寸转换
        gs_radii = gs_radii.reshape(-1)
        gs_opa = gs_opa.reshape(-1)
        # 如果椭球的半径大于半径阈值，就对其进行裁剪
        big_mask = gs_radii > radii_threshold
        # big_mask = torch.zeros_like(gs_radii)
        # 如果椭球的透明度小于指定阈值，就对其裁剪
        opa_mask = gs_opa < opacity_threshold
        # 最终 mask
        prune_mask = torch.logical_or(big_mask, opa_mask)
        valid_mask = ~prune_mask
        # 更新优化器
        optimizer, opt_tensors = self.prune_optimizer(optimizer, valid_mask)
        # 更新参数
        self.gs_position = opt_tensors["gs_pos"]
        self.gs_opacity = opt_tensors["gs_opa"]
        self.gs_color = opt_tensors["gs_rgb"]
        self.gs_covariance = opt_tensors["gs_covariance"]
        # 清空初始化统计容器，重新统计
        self.gs_numb = self.gs_position.shape[0]
        self.gs_grad_acc = self.gs_grad_acc[valid_mask]
        self.gs_statics = self.gs_statics[valid_mask]

        return optimizer, valid_mask
    
    # 更新优化器，在里面添加新的变量
    def update_optimizer(self, optimizer, new_gs_pos, new_gs_rgb, new_gs_opa, new_gs_conic):
        # 合并新数据成字典，key键值必须相同
        new_param_dict = {"gs_pos": new_gs_pos,
                          "gs_rgb": new_gs_rgb,
                          "gs_opa": new_gs_opa,
                          "gs_covariance":new_gs_conic}
        # 新变量的容器
        opt_tensors = {}
        # 将这些点加入到优化器中
        for group in optimizer.param_groups:
            # 正常情况下，一个group应该只有1个数据，比如gs_pos或者gs_opa等
            assert len(group["params"]) == 1
            # 取出相应名字的数据和参数状态，相机位姿不动
            if group["name"].startswith("se2"): 
                continue
            # 添加新参数
            ext_param = new_param_dict[group["name"]]
            # 取优化器中当前参数的状态，如果参数存在，就返回对应的状态，如果参数不存在，就返回None
            stored_state = optimizer.state.get(group['params'][0], None)
            # 如果获取的参数存在            
            if stored_state is not None:
                # 就在原始的状态后面拼接0数据，不影响旧参数
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(ext_param)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(ext_param)), dim=0)
                # 删除掉旧参数对应的
                del optimizer.state[group['params'][0]]
                # 填入新的参数
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], ext_param), dim=0).requires_grad_(True))
                optimizer.state[group['params'][0]] = stored_state
                opt_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], ext_param), dim=0).requires_grad_(True))
                opt_tensors[group["name"]] = group["params"][0]

        return optimizer, opt_tensors

    # 裁剪优化器，删除里面的部分变量
    def prune_optimizer(self, optimizer, valid_mask):
        # 剪裁后面凉的容器
        opt_tensors = {}
        # 对优化器里的点进行逐个裁剪
        for group in optimizer.param_groups:
            # 正常情况下，一个group应该只有1个数据，比如gs_pos或者gs_opa等
            assert len(group["params"]) == 1
            # 取出相应名字的数据和参数状态，相机位姿不动
            if group["name"].startswith("se2"): 
                continue
            # 取优化器中当前参数的状态，如果参数存在，就返回对应的状态，如果参数不存在，就返回None
            stored_state = optimizer.state.get(group['params'][0], None)
            # 如果获取的参数存在            
            if stored_state is not None:
                # 就在原始的状态后面拼接0数据，不影响旧参数
                stored_state["exp_avg"] = stored_state["exp_avg"][valid_mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][valid_mask]
                # 删除掉旧参数对应的
                del optimizer.state[group['params'][0]]
                # 填入新的参数
                group["params"][0] = nn.Parameter(group["params"][0][valid_mask].requires_grad_(True))
                optimizer.state[group['params'][0]] = stored_state
                opt_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0].requires_grad_(True))
                opt_tensors[group["name"]] = group["params"][0]

        return optimizer, opt_tensors

# 自定义前向和反向计算，用CUDA实现计算
class Custom_Workflow(torch.autograd.Function):
    # 前向计算，仅仅需要包含梯度需要反传的部分
    @staticmethod
    # pix_xy: [B, tiles_numb, block_numb, 2]
    # gs_numb_in_tiles: [B, tiles_numb]
    # gs_ids_in_pix: [B, pix_numb_single, max_gs_in_tile]
    # gs_cls: [gs_numb]
    # gs_pos: [B, gs_numb, 2]
    # gs_opa: [gs_numb, 1]
    # gs_rgb: [gs_numb, 3]
    # gs_conic: [gs_numb, 3]
    # bg_rgb: [3]
    def forward(ctx, pix_xy, gs_ids_in_pix, gs_cls, gs_pos, gs_opa, gs_rgb, gs_conic, bg_rgb, img_h, img_w):               
        # 获得各种数量信息
        gs_numb = gs_cls.shape[0]
        patch_numb = pix_xy.shape[0]
        pix_numb_single = gs_ids_in_pix.shape[1]
        max_gs_in_tile = gs_ids_in_pix.shape[2]
        # print("\n RRRRR", sorted_id_in_tiles[0, 0, :])
        # 在GPU上初始化显存区域
        ANGS_cuda_tools.init_GPU_memory_fw(pix_numb_single, gs_numb, img_h, img_w, patch_numb)
        # 在GPU上切分工作区间和范围，让每个 grid 阵列处理一张图片
        # ANGS_cuda_tools.clip_GPU_for_workers(p_h, p_w, patch_numb)
        # 对高斯点进行处理，计算每个高斯点的影响渲染半径, 前向渲染
        final_rgbs, final_T = ANGS_cuda_tools.render_images_fw(pix_numb_single,
                                                                max_gs_in_tile,
                                                                gs_ids_in_pix,
                                                                pix_xy, 
                                                                gs_pos, 
                                                                gs_conic, 
                                                                gs_rgb, 
                                                                gs_opa, 
                                                                bg_rgb)
        # print(final_rgbs.shape, final_T.shape, "ppppp")
        # exit()

        # 保存有梯度的张量
        ctx.save_for_backward(pix_xy, gs_pos, gs_opa, gs_rgb, gs_conic)
        # 保存常量数据
        ctx.pix_numb_single = pix_numb_single
        ctx.patch_numb = patch_numb
        ctx.max_gs_in_tile = max_gs_in_tile
        ctx.gs_ids_in_pix = gs_ids_in_pix
        ctx.gs_numb = gs_numb
        ctx.img_h = img_h
        ctx.img_w = img_w
        ctx.gs_cls = gs_cls
        ctx.bg_rgb = bg_rgb
        ctx.final_T = final_T
   
        # 注意，根据 Pytorch 的 torch.autograd.Function 规范
        # 输出数据只能是元祖或者张量信息
        return final_rgbs
    
    @staticmethod
    # 注意，forward中有哪些输出，backward就必须有哪些输入
    # 注意，forward中有哪些输入，backward就必须有哪些输出，没有输出也必须对应None
    def backward(ctx, grad_final_rgbs):
        # 承接反传需要的中间变量
        # pix_xy:[B, tiles_numb, block_numb, 2]
        pix_xy, gs_pos, gs_opa, gs_rgb, gs_conic = ctx.saved_tensors
        # 保存常量数据
        pix_numb_single = ctx.pix_numb_single
        patch_numb = ctx.patch_numb
        max_gs_in_tile = ctx.max_gs_in_tile
        gs_ids_in_pix = ctx.gs_ids_in_pix
        gs_numb = ctx.gs_numb
        img_h = ctx.img_h
        img_w = ctx.img_w
        gs_cls = ctx.gs_cls
        bg_rgb = ctx.bg_rgb
        final_T = ctx.final_T

        # 在GPU上初始化显存区域
        ANGS_cuda_tools.init_GPU_memory_bw(pix_numb_single, gs_numb, img_h, img_w, patch_numb)
        # 在GPU上切分工作区间和范围，让每个 grid 阵列处理一张图片
        # ANGS_cuda_tools.clip_GPU_for_workers(p_h, p_w, patch_numb)
        # 渲染阶段梯度反传
        outputs = ANGS_cuda_tools.render_images_bw(pix_numb_single,
                                                    max_gs_in_tile,
                                                    gs_ids_in_pix,
                                                    pix_xy, 
                                                    gs_pos, 
                                                    gs_conic, 
                                                    gs_rgb, 
                                                    gs_opa, 
                                                    bg_rgb, 
                                                    grad_final_rgbs, 
                                                    final_T)
        # 解包输出并整理尺寸
        dL_dgrgb, dL_dopa, dL_dgxy, dL_dconic_inv, dL_dpxy = outputs
        dL_dpxy = dL_dpxy.reshape(pix_xy.shape[0], -1, 2)
        
        # print(dL_dpxy.shape, dL_dgxy.shape, dL_dopa.shape, dL_dgrgb.shape, dL_dconic_inv.shape, "ddddd")
        # print("xxxx", dL_dpxy)
        # exit()

        return dL_dpxy, None, None, dL_dgxy, dL_dopa, dL_dgrgb, dL_dconic_inv, None, None, None, 

def plot_2d_points_single(tensors, title='2D Points', figsize=(6,6)):

    # 固定两组颜色
    colors = ['red', 'blue', 'green']

    fig, ax = plt.subplots(figsize=figsize)

    coords_np = tensors.cpu().numpy()
    x, y = coords_np[:, 0], coords_np[:, 1]
    
    ax.scatter(x, y, c=colors[0], s=0.1)
    
    
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.axis("equal")
    plt.legend()
    
    # 翻转 y 轴，让 (-1,-1) 在左上角，(1,1) 在右下角
    plt.gca().set_xlim(-1, 1)
    plt.gca().set_ylim(-1, 1)
    plt.gca().invert_yaxis()

    plt.show()

def plot_2d_points(coords_list, radii, labels=None, title='2D Points', figsize=(6,6)):
    """
    绘制二维坐标点，可以支持多组
    coords_list: torch.Tensor [N,2] 或 [M,2]，也可以是 list[Tensor]
    labels: 每组点的标签 (list[str])，可选
    """
    if isinstance(coords_list, torch.Tensor):
        coords_list = [coords_list]

    # 固定两组颜色
    colors = ['red', 'blue', 'green']

    fig, ax = plt.subplots(figsize=figsize)

    for i, coords in enumerate(coords_list):
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("Each coords tensor must be of shape [N, 2]")
        
        coords_np = coords.cpu().numpy()
        x, y = coords_np[:, 0], coords_np[:, 1]
        
        label = labels[i] if labels is not None else f"set {i+1}"

        if i == 0:
            pts_size = 5
        if i == 1:
            pts_size = 40
        if i == 2:
            pts_size = 30

        ax.scatter(x, y, c=colors[i], s=pts_size, label=label)
        
        if i == 1:
            for xx, yy in zip(x, y):
                circle = Circle((xx, yy), radii[0].cpu().numpy(), color=colors[i], alpha=0.2)
                ax.add_patch(circle)
    
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.axis("equal")
    plt.legend()
    
    # 翻转 y 轴，让 (-1,-1) 在左上角，(1,1) 在右下角
    plt.gca().set_xlim(-1, 1)
    plt.gca().set_ylim(-1, 1)
    plt.gca().invert_yaxis()

    plt.show()

