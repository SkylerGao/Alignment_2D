import torch
import logging


import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from B_utils import Visualize_Tools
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
        # 间隔多少轮合并/分裂高斯球信息
        self.update_step = self.system_info['update_step']
        self.grad_t = self.system_info['grad_t']
        self.radii_t = self.system_info['radii_t']
        self.opa_t = self.system_info['opa_t']
        self.den_step = self.system_info['density_step']
        # 梯度累加函数容器，用来后续裁剪或者合并高斯点
        # 会在每次剪裁复制完毕后重新初始化
        self.gs_grad_acc = torch.zeros([self.gs_numb], device=self.device)
        self.gs_statics = torch.zeros([self.gs_numb], device=self.device)
        # 注册可学习参数
        self.register_params()
        # 初始化可视化工具
        self.vis_tools = Visualize_Tools(self.system_info, self.img_h, self.img_w)

    # 前向计算，输入是[-1, 1]的归一化图像坐标
    # 输入坐标格式：[B, H, W, 2]
    # step_r 是统一格式需求
    def forward(self, xy, step_r=None, proj_gs_pix=None):
        cur_batch = xy.shape[0]
        cur_h, cur_w = xy.shape[1], xy.shape[2]
        # 给定每个高斯点的ID索引
        self.gs_ids = torch.arange(0, self.gs_numb, dtype=torch.int32, device=self.device)
        # 映射计算逻辑 [0, 1]
        self.gs_opa = torch.sigmoid(self.gs_opacity)
        # self.gs_rgb = torch.sigmoid(self.gs_color)
        self.gs_rgb = self.gs_color
        # [-1, 1]
        self.gs_pos = self.act_gs_pos(self.img_h, self.img_w)
        # 渲染的时候这个属性是False
        if self.gs_pos.requires_grad: self.gs_pos.retain_grad()
        # 对称 + 半正定约束
        self.gs_conic = self.cholesky_cov(self.gs_covariance)
        # 前向计算过程
        # out_rgbs: [B*H*W, 3]
        # out_gs_id: [B, H*W, GS_BUFFER]
        out_rgbs, self.out_gs_id, self.out_radii = Custom_Workflow.apply(xy.reshape(cur_batch, -1, 2),
                                                                        self.gs_pos,
                                                                        self.gs_opa,
                                                                        self.gs_rgb,
                                                                        self.gs_conic,
                                                                        self.bg_rgb,
                                                                        cur_h, cur_w,
                                                                        self.img_h, self.img_w,
                                                                        self.gs_ids)
        
        # 测试
        # self.vis_tools.vis_gaussian_ball(self.gs_pos.detach()[], 
        #                                  self.gs_conic.detach()[self.out_gs_id < self.gs_numb])
        
        # 调整尺寸
        out_rgbs_reshape = out_rgbs.reshape(cur_batch, cur_h, cur_w, 3).permute(0, 3, 1, 2)
        # 约束范围
        final_rgbs = torch.sigmoid(out_rgbs_reshape)
        # [B, 3]
        return final_rgbs

    # 创建合并特征出RGB的mlp网络
    def register_params(self):
        # 基础初始化数据
        # 高斯点初始化需要和图像一致
        xy_base = (torch.rand([self.gs_numb, 2]) - 0.5) * 2
        opacity_base = torch.ones([self.gs_numb, 1]) * 0.1
        rgb_base = torch.ones([self.gs_numb, 3]) * 0.1
        # 2D空间协
        # 方差矩阵的三个元素
        covariance = torch.ones([self.gs_numb, 3]) * 0.1

        self.register_parameter(name="gs_position", param=nn.Parameter(xy_base, requires_grad=True))
        self.register_parameter(name="gs_opacity", param=nn.Parameter(opacity_base, requires_grad=True))
        self.register_parameter(name="gs_color", param=nn.Parameter(rgb_base, requires_grad=True))
        self.register_parameter(name="gs_covariance", param=nn.Parameter(covariance, requires_grad=True))

    # 相机位姿处理函数
    def act_gs_pos(self, img_h, img_w):
        img_radio = img_h/img_w
        # 高比长大
        if (img_radio > 1.):
            gs_pos_y = self.gs_position[:,:1]
            gs_pos_x = self.gs_position[:,1:] / img_radio
        # 长比高大
        else:
            gs_pos_x = self.gs_position[:,:1]
            gs_pos_y = self.gs_position[:,1:] * img_radio

        gs_pos_xy = torch.cat([gs_pos_x, gs_pos_y], dim=-1).clamp(-1., 1.)

        return gs_pos_xy
    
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
        # print(final_rgbs.shape, "kklkkk")
        # exit()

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
    # pix_xy: [B, H*W, 2]
    def forward(ctx, pix_xy, gs_pos, gs_opa, gs_rgb, gs_conic, bg_rgb, p_h, p_w, img_h, img_w, gs_ids):
        # 获得各种数量信息
        patch_numb = pix_xy.shape[0]
        pix_numb_single = pix_xy.shape[1]
        pix_numb = patch_numb*pix_numb_single
        gs_numb = gs_pos.shape[0]
        # 在GPU上初始化显存区域
        GS_cuda_tools.init_GPU_memory_fw(pix_numb_single, gs_numb, img_h, img_w, patch_numb)
        # 在GPU上切分工作区间和范围，让每个 grid 阵列处理一张图片
        GS_cuda_tools.clip_GPU_for_workers(p_h, p_w, patch_numb)
        # 对高斯点进行处理，计算每个高斯点的影响渲染半径，并为每个高斯点赋予ID数值
        out_radii = GS_cuda_tools.process_gs_for_render(gs_numb, gs_conic, max(p_h, p_w))
        # 对像素点进行处理，计算每个像素对应渲染所用的高斯点是哪些，最多 self.max_gs 个
        # [B, H*W, 20]
        out_gs_id = GS_cuda_tools.gs_index_for_render(pix_numb_single, pix_numb, gs_numb, pix_xy, gs_pos, gs_conic, gs_ids)
        # 前向渲染
        final_rgbs, final_T = GS_cuda_tools.render_images_fw(pix_numb_single, 
                                                            pix_numb, 
                                                            gs_numb, 
                                                            pix_xy, 
                                                            gs_pos, 
                                                            gs_conic, 
                                                            gs_rgb, 
                                                            gs_opa, 
                                                            bg_rgb)
        # 保存有梯度的张量
        ctx.save_for_backward(pix_xy, gs_pos, gs_opa, gs_rgb, gs_conic)
        # 保存常量数据
        ctx.pix_numb_single = pix_numb_single
        ctx.patch_numb = patch_numb
        ctx.pix_numb = pix_numb
        ctx.gs_numb = gs_numb
        ctx.img_h = img_h
        ctx.img_w = img_w 

        ctx.bg_rgb = bg_rgb
        ctx.final_T = final_T
        ctx.mark_gs_id = out_gs_id
        ctx.radii = out_radii
        ctx.p_h = p_h
        ctx.p_w = p_w
        
        # 注意，根据 Pytorch 的 torch.autograd.Function 规范
        # 输出数据只能是元祖或者张量信息
        return final_rgbs, out_gs_id, out_radii
    
    @staticmethod
    # 注意，forward中有哪些输出，backward就必须有哪些输入
    # 注意，forward中有哪些输入，backward就必须有哪些输出，没有输出也必须对应None
    def backward(ctx, grad_final_rgbs, grad_out_gs_id=None, grad_out_radii=None):
        # 承接反传需要的中间变量
        pix_xy, gs_pos, gs_opa, gs_rgb, gs_conic = ctx.saved_tensors
        # 保存常量数据
        pix_numb_single = ctx.pix_numb_single
        patch_numb = ctx.patch_numb
        pix_numb = ctx.pix_numb
        gs_numb = ctx.gs_numb
        img_h = ctx.img_h
        img_w = ctx.img_w

        mark_gs_id = ctx.mark_gs_id
        bg_rgb = ctx.bg_rgb
        final_T = ctx.final_T
        p_h = ctx.p_h
        p_w = ctx.p_w

        # 在GPU上初始化显存区域
        GS_cuda_tools.init_GPU_memory_bw(pix_numb_single, gs_numb, img_h, img_w, patch_numb)
        # 在GPU上切分工作区间和范围，让每个 grid 阵列处理一张图片
        GS_cuda_tools.clip_GPU_for_workers(p_h, p_w, patch_numb)
        # 渲染阶段梯度反传
        outputs = GS_cuda_tools.render_images_bw(pix_numb_single, 
                                                pix_numb, 
                                                gs_numb,
                                                pix_xy, 
                                                gs_pos, 
                                                gs_conic, 
                                                gs_rgb, 
                                                gs_opa, 
                                                bg_rgb, 
                                                grad_final_rgbs, 
                                                mark_gs_id, 
                                                final_T)
        # 解包输出并整理尺寸
        dL_dgrgb, dL_dopa, dL_dgxy, dL_dconic_inv, dL_dpxy = outputs
        dL_dpxy = dL_dpxy.reshape(pix_xy.shape[0], -1, 2)
        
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

