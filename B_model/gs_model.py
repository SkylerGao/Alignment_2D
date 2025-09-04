import torch
import logging


import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from .cuda.gs_model.cuda_setup import GS_cuda_tools

class GS_Model(nn.Module):
    def __init__(self, system_info, img_h, img_w):
        self.system_info = system_info
        logging.info('Creating Gaussian Model...')
        super(GS_Model, self).__init__()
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
        # 注册可学习参数
        self.register_params()
        # 给定每个高斯点的ID索引
        self.gs_ids = torch.arange(0, self.gs_numb, dtype=torch.int32, device=self.device)


    # 前向计算，输入是[-1, 1]的归一化图像坐标
    # 输入坐标格式：[B, H, W, 2]
    # step_r 是统一格式需求
    def forward(self, xy, step_r=None):
        cur_batch = xy.shape[0]
        cur_h, cur_w = xy.shape[1], xy.shape[2]
        # 映射计算逻辑 [0, 1]
        self.gs_opa = torch.sigmoid(self.gs_opacity)
        # self.gs_rgb = torch.sigmoid(self.gs_color)
        self.gs_rgb = self.gs_color
        # [-1, 1]
        self.gs_pos = 2*torch.sigmoid(self.gs_position) - 1
        # 对称 + 半正定约束
        self.gs_conic = self.cholesky_cov(self.gs_covariance)        
        # # FFFFF
        # xy = xy.reshape(cur_batch, -1, 2)[:,:1,:]
        # 前向计算过程
        # out_rgbs: [B*H*W, 3]
        out_rgbs = Custom_Workflow.apply(xy.reshape(cur_batch, -1, 2),
                                        self.gs_pos,
                                        self.gs_opa,
                                        self.gs_rgb,
                                        self.gs_conic,
                                        self.bg_rgb,
                                        cur_h, cur_w,
                                        self.img_h, self.img_w,
                                        self.gs_ids)
        # 调整尺寸
        out_rgbs_reshape = out_rgbs.reshape(cur_batch, cur_h, cur_w, 3).permute(0, 3, 1, 2)
        # 约束范围
        final_rgbs = torch.sigmoid(out_rgbs_reshape)
        # [B, 3]
        return final_rgbs

    # 创建合并特征出RGB的mlp网络
    def register_params(self):
        # 基础初始化数据
        xy_base = (torch.rand([self.gs_numb, 2]) - 0.5) * 5
        opacity_base = torch.ones([self.gs_numb, 1]) * 0.1
        rgb_base = torch.ones([self.gs_numb, 3]) * 0.1
        # 2D空间协方差矩阵的三个元素
        covariance = torch.ones([self.gs_numb, 3]) * 0.1

        self.register_parameter(name="gs_position", param=nn.Parameter(xy_base, requires_grad=True))
        self.register_parameter(name="gs_opacity", param=nn.Parameter(opacity_base, requires_grad=True))
        self.register_parameter(name="gs_color", param=nn.Parameter(rgb_base, requires_grad=True))
        self.register_parameter(name="gs_covariance", param=nn.Parameter(covariance, requires_grad=True))

    def cholesky_cov(self, gs_covariance):
        # 通过 softplus 保证对角线 > 0
        a = F.softplus(gs_covariance[:, 0]) + 1e-6
        b = gs_covariance[:, 1]
        c = F.softplus(gs_covariance[:, 2]) + 1e-6

        # 构造下三角矩阵 L
        # L = [[a, 0],
        #      [b, c]]
        # 协方差 Σ = L L^T
        sigma_xx = a * a
        sigma_xy = a * b
        sigma_yy = b * b + c * c

        return torch.stack([sigma_xx, sigma_xy, sigma_yy], dim=1)

    # 合并或者拆分
    def densify_and_prune(self, cur_step):
        
        pass

# 自定义前向和反向计算，用CUDA实现计算
class Custom_Workflow(torch.autograd.Function):

    # 前向计算，仅仅需要包含梯度需要反传的部分
    @staticmethod
    # pix_xy: [B, H*W, 2]
    def forward(ctx, pix_xy, gs_pos, gs_opa, gs_rgb, gs_conic, bg_rgb, p_h, p_w, img_h, img_w, gs_ids):
        # 在GPU上初始化显存区域
        GS_cuda_tools.init_GPU_memory(pix_xy, gs_pos, img_h, img_w, pix_xy.shape[0])
        # 对高斯点进行处理，计算每个高斯点的影响渲染半径，并为每个高斯点赋予ID数值
        out_radii = GS_cuda_tools.process_gs_for_render(gs_pos, gs_conic, max(p_h, p_w))
        # 对像素点进行处理，计算每个像素对应渲染所用的高斯点是哪些，最多 self.max_gs 个
        # [B*max_gs*H*W]
        out_gs_id = GS_cuda_tools.gs_index_for_render(pix_xy, gs_pos, gs_conic, gs_ids)

        # choice_pix_id = out_gs_id
        # mask_id = choice_pix_id < gs_pos.shape[0]
        # ava_ids = choice_pix_id[mask_id]
        
        # print("SSSSSSSSSSSSSSSSSSSSS")
        # print("CUR_XY", pix_xy)
        # print("GS_POS", gs_pos[ava_ids])
        # print("GS_RGB", gs_rgb[ava_ids])
        # print("GS_OPA", gs_opa[ava_ids])
        # print("GS_COV", gs_conic[ava_ids])
        # print("EEEEEEEEEEEEEEEEEEEEE")
        # exit()
        
        # plot_2d_points([gs_pos, pix_xy.reshape(-1, 2)[idx_pix:(idx_pix+1)], gs_pos[ava_ids]], out_radii,
        #                labels=None, title='2D Points', figsize=(6,6))       
        # plot_2d_points([gs_pos, pix_xy.reshape(-1, 2), gs_pos[ava_ids]], out_radii,
        #                labels=None, title='2D Points', figsize=(6,6))       
        
        # 开始使用相应的高斯点进行渲染
        # 以tensor输入
        final_rgbs, final_T = GS_cuda_tools.render_images_fw(pix_xy, gs_pos, gs_conic, gs_rgb, gs_opa, bg_rgb)
        # 保存有梯度的张量
        ctx.save_for_backward(pix_xy, gs_pos, gs_opa, gs_rgb, gs_conic)
        ctx.bg_rgb = bg_rgb
        ctx.final_T = final_T
        ctx.mark_gs_id = out_gs_id
        ctx.radii = out_radii
        ctx.p_h = p_h
        ctx.p_w = p_w 

        # 注意，根据 Pytorch 的 torch.autograd.Function 规范
        # 输出数据只能是元祖或者张量信息
        return final_rgbs
    
    @staticmethod
    # 注意，forward中有哪些输出，backward就必须有哪些输入
    # 注意，forward中有哪些输入，backward就必须有哪些输出，没有输出也必须对应None
    def backward(ctx, grad_final_rgbs):
        # 承接反传需要的中间变量
        pix_xy, gs_pos, gs_opa, gs_rgb, gs_conic = ctx.saved_tensors
        mark_gs_id = ctx.mark_gs_id
        bg_rgb = ctx.bg_rgb
        final_T = ctx.final_T
        p_h = ctx.p_h
        p_w = ctx.p_w
        # radii = ctx.radii

        # print(mark_gs_id, "iiiiii")
        # print("pix_xy", pix_xy.shape, pix_xy) # [1, 1, 2]
        # print("gs_pos", gs_pos.shape, gs_pos) # [5, 2]
        # print("gs_opa", gs_opa.shape, gs_opa) # [5, 1]
        # print("gs_rgb", gs_rgb.shape, gs_rgb) # [5, 3]
        # print("gs_conic", gs_conic.shape, gs_conic) # [5, 3]

        # 在GPU上初始化显存区域
        GS_cuda_tools.init_GPU_memory(pix_xy, gs_pos, p_h, p_w, pix_xy.shape[0])
        # 渲染阶段梯度反传
        outputs = GS_cuda_tools.render_images_bw(pix_xy, gs_pos, gs_conic, gs_rgb, gs_opa, bg_rgb, 
                                                 grad_final_rgbs, mark_gs_id, final_T)
        # 解包输出并整理尺寸
        dL_dgrgb, dL_dopa, dL_dgxy, dL_dconic_inv, dL_dpxy = outputs
        dL_dpxy = dL_dpxy.reshape(pix_xy.shape[0], -1, 2)

        # choice_pix_id = mark_gs_id#[20*idx_pix : (20*idx_pix + 20)]
        # mask_id = choice_pix_id < gs_pos.shape[0]
        # ava_ids = choice_pix_id[mask_id]
        
        # print("dL_dgxy", dL_dgxy[ava_ids])
        # print("dL_dopa", dL_dopa[ava_ids])
        # print("dL_dgrgb", dL_dgrgb[ava_ids])
        # print("dL_dconic_inv", dL_dconic_inv[ava_ids])

        return dL_dpxy, dL_dgxy, dL_dopa, dL_dgrgb, dL_dconic_inv, None, None, None, None, None, None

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

