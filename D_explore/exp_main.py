import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
import matplotlib.patches as patches

import torch
import numpy as np

from cuda.cuda_setup import EXP_cuda_tools

class EXP_Figure():
    def __init__(self):
        # patch数量
        self.patch_numb = 3
        # 初始化高斯点的数量
        self.init_gs_numb = 2000
        # 图片的尺寸
        self.img_w = 480
        self.img_h = 360
        # patch的长和宽
        self.p_w = 250
        self.p_h = 250
        # block/tile尺寸
        self.block_x = 16
        self.block_y = 16
        # 可视化信息
        self.color = [[255, 0, 0], [64, 175, 255], [147, 20, 255], [255, 215, 0], [0, 255, 0]]
        self.labels = ["Red", "Blue", "Purple", "Yellow", "Green"]
        self.gs_color = [[150, 150, 150], [255, 128, 0], [255, 105, 180]]    
        # 初始化图片
        self.fig, self.ax, self.crtl = self.init_figure(self.img_w, self.img_h)
        # 初始化patch图像坐标系下的的顶点和tiles锚点坐标
        # self.init_pts: [B, 4, 2]
        # self.init_tile_ctrs: [B, N, 2]
        self.init_pts, self.init_tile_ctrs, self.tiles_x, self.tiles_y = self.init_corners_and_tiles(self.patch_numb)
        # 初始化高斯点的位置, 这个变量是 tensor
        test1 = self.proj_patch_to_img(self.init_tile_ctrs[0])
        print(test1, "lllll")
        exit()
        
        self.init_gs = self.init_gs_pts(self.init_gs_numb)
        # 测试用
        self.init_img = self.init_image_pts(self.img_w, self.img_h)
        # 添加按键和滑动条
        self.add_button_func()
        self.add_slider_func()
        # 初始化一些中间变量
        self.theta_for_boxes = [0. for i in range(self.patch_numb)]
        self.tx_for_boxes = [0. for i in range(self.patch_numb)]
        self.ty_for_boxes = [0. for i in range(self.patch_numb)]
        self.polygon_patches = [None for i in range(self.patch_numb)]
        self.scatter_corners = [None for i in range(self.patch_numb)]
        self.scatter_gs = [None for i in range(self.patch_numb)]
        # 初始绘制patches
        for ii in range(self.patch_numb):
            self.cur_box_idx = ii
            cur_corner = self.init_pts[self.cur_box_idx]
            cur_center = self.init_tile_ctrs[self.cur_box_idx]
            cur_color = np.array(self.color[self.cur_box_idx])/255.
            self.update_patch(cur_corner, cur_center, 0., 0., 0., cur_color)
        # 恢复成 0 状态
        self.cur_box_idx = 0 # 当前选中Box的索引

    # 初始化画布
    def init_figure(self, img_w, img_h):
        # 初始化画布
        fig = plt.figure(figsize=(16, 9))
        # 左侧绘图区
        ax_display = fig.add_axes([0.05, 0.1, 0.55, 0.8])  # [left, bottom, width, height]
        ax_display.set_title("Show Region")

        # 设置坐标范围，原点在中心
        ax_display.set_xlim(-1.0, 1.0)
        ax_display.set_ylim(1.0, -1.0) # 翻转Y轴, 右上角[-1, -1]
        ax_display.set_aspect('equal', 'box')

        # 标记图片区域
        radio = img_w / img_h
        if img_w >= img_h:
            left_corner_x = -1.0
            left_corner_y = -1.0 / radio
            img_x = 2.0
            img_y = 2.0 / radio
        else:
            left_corner_x = -1.0 * radio
            left_corner_y = -1.0
            img_x = 2.0 * radio
            img_y = 2.0

        # 左下角坐标
        left_corners = (left_corner_x, left_corner_y)
        
        rect = patches.Rectangle(
            left_corners,           # 左下角坐标
            img_x, img_y,           # 宽，高
            linewidth=1,
            edgecolor='black',
            # facecolor='lightgray',
            facecolor='black',
            alpha=0.5
        )

        ax_display.add_patch(rect)

        # 右侧控制区域
        ax_control = fig.add_axes([0.65, 0.1, 0.3, 0.8])
        ax_control.axis("off")
        ax_control.set_title("Controls")

        return fig, ax_display, ax_control

    # 增加按键功能
    def add_button_func(self):
        # 单选按钮区域
        ax_radio = self.fig.add_axes([0.65, 0.65, 0.25, 0.25])  # 区域可以调大一点
        cur_labels = [label for label in self.labels[:self.patch_numb]]
        self.radio = RadioButtons(ax_radio, cur_labels)
        self.radio.on_clicked(self.button_operation)
        # 添加重置按钮
        ax_reset = self.fig.add_axes([0.72, 0.10, 0.12, 0.05])  # 右下角
        self.btn_reset = Button(ax_reset, 'Reset')
        self.btn_reset.on_clicked(self.reset_all_boxes)

    # 增加滑块功能
    def add_slider_func(self):
        # 旋转角度
        self.ax_slider_rot = self.fig.add_axes([0.65, 0.5, 0.25, 0.03])
        self.slider_rot = Slider(self.ax_slider_rot, "Theta", -180, 180, valinit=0)
        self.slider_rot.on_changed(self.slider_rot_operation)

        # 水平位移
        self.ax_slider_tx = self.fig.add_axes([0.65, 0.4, 0.25, 0.03])
        self.slider_tx = Slider(self.ax_slider_tx, "Shift_X", -1., 1., valinit=0)
        self.slider_tx.on_changed(self.slider_tx_operation)

        # 垂直位移
        self.ax_slider_ty = self.fig.add_axes([0.65, 0.3, 0.25, 0.03])
        self.slider_ty = Slider(self.ax_slider_ty, "Shift_Y", -1., 1., valinit=0)
        self.slider_ty.on_changed(self.slider_ty_operation)

    # 返回patch的顶点和区域坐标
    def init_corners_and_tiles(self, numbs):
        # 方便画图, 顺序: [lb, rb, rt, lt]
        corners_patch = np.array([[self.p_h, 0.], [self.p_h, self.p_w], [0., self.p_w], [0., 0.]])
        # corners = self.proj_patch_to_img(corners_patch)
        # 复制指定份数
        b_corners_norm = np.tile(corners_patch, (numbs, 1, 1))
        
        ########### 计算tiles中心
        # 在图像坐标系绘制锚点
        tiles_std_nx = int(np.floor(self.p_w / self.block_x))
        tiles_std_ny = int(np.floor(self.p_h / self.block_y))
        # 标准尺寸的锚点
        tile_x = np.arange(0, self.p_w, self.block_x)
        tile_y = np.arange(0, self.p_h, self.block_y)
        last_cx = np.array([tile_x[-1] + (self.p_w - tile_x[-1]) // 2])
        last_cy = np.array([tile_y[-1] + (self.p_h - tile_y[-1]) // 2])
        # 合并中心锚点
        tile_cx = np.concatenate([tile_x[:tiles_std_nx] + self.block_x//2, last_cx], axis=-1)
        tile_cy = np.concatenate([tile_y[:tiles_std_ny] + self.block_y//2, last_cy], axis=-1)
        # 坐标
        tiles_grids_x, tiles_grids_y = np.meshgrid(tile_cx, tile_cy, indexing='xy')
        tiles_xy = np.stack([tiles_grids_x.reshape(-1), tiles_grids_y.reshape(-1)], axis=1)
        # 复制指定份数
        b_tiles_norm = np.tile(tiles_xy, (numbs, 1, 1))
        # 标尺需要添加最后一个维度
        tile_ruler_x = np.concatenate([tile_x, np.array([self.p_w])], axis=-1)
        tile_ruler_y = np.concatenate([tile_y, np.array([self.p_h])], axis=-1)
        # 图像坐标系中间区域的索引
        return b_corners_norm, b_tiles_norm, tile_ruler_x, tile_ruler_y

    # 初始化高斯点
    def init_gs_pts(self, gs_numbs):
        gs_base = (torch.rand([gs_numbs, 2]) - 0.5) * 2
        img_radio = self.img_h / self.img_w
        # 高比长大
        if (img_radio > 1.):
            anchor_x = gs_base[:,:1] / img_radio
            anchor_y = gs_base[:,1:]
        # 长比高大
        else:
            anchor_x = gs_base[:,:1]
            anchor_y = gs_base[:,1:] * img_radio
        # 高斯点位置
        anchor_xy = torch.cat([anchor_x, anchor_y], dim=-1).clamp(-1., 1.)
        return anchor_xy
    
    # 初始化图像像素
    def init_image_pts(self, img_w, img_h):
        y_range = torch.arange(0., img_h) + 0.5
        x_range = torch.arange(0., img_w) + 0.5
        # 生成标准图像下的坐标阵列
        x_grid, y_grid = torch.meshgrid(x_range, y_range, indexing='xy') # [H,W]
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).reshape(-1,2)    # [HW,2]
        # 比例系数
        radio = 1. / max(img_h, img_w)
        # 线性投影, 生成投影矩阵
        proj_mat = torch.tensor([[2.*radio, 0., -img_w * radio],
                                 [0., 2.*radio, -img_h * radio]])
        # 对原始图像进行投影，投影到 [-1, 1]
        hom_xy = self.mat2hom(xy_grid)
        # ([2, 3] @ [3, N].T).T
        norm_xy = (proj_mat @ hom_xy.T).T
        norm_xy = norm_xy[None]
     
        return norm_xy
    
    # 更新Patches的位置
    # cur_corner: patch坐标系下的角点
    # cur_center: patch坐标系下的锚点
    def update_patch(self, cur_corner, cur_center, theta, shift_x, shift_y, norm_color):
        theta = np.array([theta])
        shift_x = np.array([shift_x])
        shift_y = np.array([shift_y])
        # 每个高斯点触碰到的patch数量
        gs_touched_patches = torch.zeros([self.init_gs_numb, self.patch_numb], dtype=torch.bool, device='cuda')
        # 每个高斯点所在patch的tiles坐标
        gs_in_tiles_x = torch.zeros([self.init_gs_numb, self.patch_numb], device='cuda')
        gs_in_tiles_y = torch.zeros([self.init_gs_numb, self.patch_numb], device='cuda')
        # 更新旋转矩阵
        # [N, 2, 3]
        rt_mat = self.se2_to_SE2(theta, shift_x, shift_y)
        # [B, N, 2]
        new_corners = self.proj_patch_to_img(cur_corner, rt_mat)
        new_centers = self.proj_patch_to_img(cur_center, rt_mat)
        # 将高斯点位置投影回图像
        rad_box = np.deg2rad(self.theta_for_boxes)
        rt_mats = self.se2_to_SE2(rad_box, self.tx_for_boxes, self.ty_for_boxes)
        # [B, N, 2]
        gs_in_patches = self.proj_img_to_patch(self.init_gs, rt_mats)
        
        # rt_mat = self.se2_to_SE2(np.array([0]), np.array([0]), np.array([0]))
        # gs_in_patches = self.proj_img_to_patch(self.init_img[0], rt_mat)
        # print(gs_in_patches, "vvddddd")
        # exit()

        # 计算高斯锚点
        EXP_cuda_tools.gen_anchors_for_patches(self.init_gs, 
                                               torch.from_numpy(gs_in_patches).to(torch.float32).to('cuda'), 
                                               torch.from_numpy(self.tiles_x).to(torch.float32).to('cuda'), 
                                               torch.from_numpy(self.tiles_y).to(torch.float32).to('cuda'), 
                                               self.p_h, self.p_w, 
                                               self.init_gs_numb,
                                               gs_touched_patches,
                                               gs_in_tiles_x,
                                               gs_in_tiles_y)
        # 碰触到patch的高斯点
        mask_class1 = (gs_touched_patches.sum(dim=-1) == 0).cpu().numpy() # 孤点
        mask_class2 = (gs_touched_patches.sum(dim=-1) == 1).cpu().numpy() # 单图点
        mask_class3 = (gs_touched_patches.sum(dim=-1) > 1).cpu().numpy()  # 共视域点
        # 处理并返回
        # 删除上一次的矩形和散点
        if self.polygon_patches[self.cur_box_idx] is not None:
            self.polygon_patches[self.cur_box_idx].remove()
        if self.scatter_corners[self.cur_box_idx] is not None:
            self.scatter_corners[self.cur_box_idx].remove()
        if self.scatter_gs[self.cur_box_idx] is not None:
            self.scatter_gs[self.cur_box_idx].remove()
        # 绘图
        cur_patch = patches.Polygon(new_corners.squeeze(), closed=True, edgecolor=norm_color, facecolor='none', linewidth=1)
        self.polygon_patches[self.cur_box_idx] = cur_patch
        # 删除之前的框，并添加新patches
        self.ax.add_patch(cur_patch)
        # 同时绘制四个顶点和tiles中央点
        cat_pts_all = np.concatenate([new_corners.squeeze(), new_centers.squeeze()], axis=0)
        size_pts = np.ones([cat_pts_all.shape[0]]) * 1.
        size_pts[3] = 50 # 左上角为标记点
        cur_scatter = self.ax.scatter(cat_pts_all[:, 0], 
                                      cat_pts_all[:, 1], 
                                      color=norm_color, 
                                      marker='o', 
                                      s=size_pts, 
                                      label='corners')
        # 对所有高斯点进行分色绘制，表示不同的类别
        cur_gs_color = np.zeros([self.init_gs_numb, 3])
        cur_gs_color[mask_class1] = np.array(self.gs_color[0])/255. # 孤点
        cur_gs_color[mask_class2] = np.array(self.gs_color[1])/255. # 单图点
        cur_gs_color[mask_class3] = np.array(self.gs_color[2])/255. # 共视域点
        gs_scatter = self.ax.scatter(self.init_gs[:, 0], 
                                      self.init_gs[:, 1], 
                                      c=cur_gs_color, 
                                      marker='o', 
                                      s=5, 
                                      label='corners')
        
        self.scatter_corners[self.cur_box_idx] = cur_scatter
        self.scatter_gs[self.cur_box_idx] = gs_scatter

    # 旋转平移矩阵
    # theta: [N]
    # tx: [N]
    # ty: [N]
    def se2_to_SE2(self, theta, tx, ty):
        # [N, 2, 2]
        R_mat = self.so2_to_SO2(theta)
        # [2, 3]
        t = np.stack([tx, ty], axis=-1)[..., None]  # [N, 2, 1]
        # 合并 -> [N, 2, 3]
        RT_mat = np.concatenate([R_mat, t], axis=-1)
        return RT_mat
    
    # 旋转矩阵
    # theta: [N] 
    # 返回: [N, 2, 2]
    def so2_to_SO2(self, theta):
        c = np.cos(theta)
        s = np.sin(theta)
        # [N, 2, 2]
        R = np.stack([np.stack([c, -s], axis=-1), np.stack([s,  c], axis=-1)], axis=-2)
        return R

    # 计算RT的逆矩阵
    # inv_RT: [B, 2, 3]
    def inv_SE2(self, RT):
        R = RT[:, :, :2]
        t = RT[:, :, 2:]
        # [B, 2, 2]
        R_inv = R.transpose(0, 2, 1)
        # [B, 2, 1]
        t_inv = -R_inv @ t   # -R^T t
        RT_inv = np.concatenate([R_inv, t_inv], axis=-1)  # 拼回 [2x3]
        return RT_inv
    
    # 将矩阵变为增广矩阵
    # xy: [N, x]
    def mat2hom(self, xy):
        hom_mat = np.concatenate([xy, np.ones([xy.shape[0], 1])], axis=-1)
        return hom_mat

    # 点击按钮执行的函数
    def button_operation(self, idx):
        # 点到那个，就选对应的Box
        self.cur_box_idx = self.labels.index(idx)
        # 切换回相应的Box状态
        cur_theta = self.theta_for_boxes[self.cur_box_idx]
        cur_tx = self.tx_for_boxes[self.cur_box_idx]
        cur_ty = self.ty_for_boxes[self.cur_box_idx]
        # 恢复进度条状态
        self.slider_rot.set_val(cur_theta)
        self.slider_tx.set_val(cur_tx)
        self.slider_ty.set_val(cur_ty)

    # 旋转相关
    def slider_rot_operation(self, val):
        cur_theta = np.deg2rad(val)
        # 更新数值
        self.theta_for_boxes[self.cur_box_idx] = val
        cur_corners = self.init_pts[self.cur_box_idx]
        cur_tile_ctrs = self.init_tile_ctrs[self.cur_box_idx]
        cur_color = np.array(self.color[self.cur_box_idx])/255.
        # 其它参数也需要
        cur_tx = self.tx_for_boxes[self.cur_box_idx]
        cur_ty = self.ty_for_boxes[self.cur_box_idx]

        self.update_patch(cur_corners, cur_tile_ctrs, cur_theta, cur_tx, cur_ty, cur_color)

    # 平移相关
    def slider_tx_operation(self, val):
        cur_tx = val
        self.tx_for_boxes[self.cur_box_idx] = cur_tx
        cur_corners = self.init_pts[self.cur_box_idx]
        cur_tile_ctrs = self.init_tile_ctrs[self.cur_box_idx]
        cur_color = np.array(self.color[self.cur_box_idx])/255.
        # 其它参数也需要
        cur_theta_rad = self.theta_for_boxes[self.cur_box_idx]
        cur_theta = np.deg2rad(cur_theta_rad)
        cur_ty = self.ty_for_boxes[self.cur_box_idx]
        self.update_patch(cur_corners, cur_tile_ctrs, cur_theta, cur_tx, cur_ty, cur_color)

    # 平移相关
    def slider_ty_operation(self, val):
        cur_ty = val
        self.ty_for_boxes[self.cur_box_idx] = cur_ty
        cur_corners = self.init_pts[self.cur_box_idx]
        cur_tile_ctrs = self.init_tile_ctrs[self.cur_box_idx]
        cur_color = np.array(self.color[self.cur_box_idx])/255.
        # 其它参数也需要
        cur_theta_rad = self.theta_for_boxes[self.cur_box_idx]
        cur_theta = np.deg2rad(cur_theta_rad)
        cur_tx = self.tx_for_boxes[self.cur_box_idx]
        self.update_patch(cur_corners, cur_tile_ctrs, cur_theta, cur_tx, cur_ty, cur_color)
    
    # 复位所有初始信息
    def reset_all_boxes(self, event):
        # 重置所有框的参数
        for ii in range(self.patch_numb):
            self.cur_box_idx = ii
            # 保存框清零
            self.theta_for_boxes[ii] = 0.
            self.tx_for_boxes[ii] = 0.
            self.ty_for_boxes[ii] = 0.
            # 所有框恢复初始位置
            cur_corners = self.init_pts[ii]
            cur_tile_ctrs = self.init_tile_ctrs[ii]
            cur_color = np.array(self.color[ii]) / 255.
            self.update_patch(cur_corners, cur_tile_ctrs, 0., 0., 0., cur_color)
        # 重置索引
        self.cur_box_idx = 0
        self.radio.set_active(0)
        # 重置进度条
        self.slider_rot.set_val(0.)
        self.slider_tx.set_val(0.)
        self.slider_ty.set_val(0.)

    # 将图像全局坐标投影到patch的局部坐标
    # xy: [N, 2]
    # RT: [B, 2, 3]
    def proj_img_to_patch(self, xy, RT=None):
        # 如果RT不是空
        if RT is not None:
            # RT: [B, 2, 3]
            hom_xy = self.mat2hom(xy)[None]
            RT_inv = self.inv_SE2(RT)
            # [B, 2, 3] @ [1, N, 3]
            xy = (RT_inv @ hom_xy.transpose(0, 2, 1)).transpose(0, 2, 1)
        # 映射回patch
        max_length = max(self.img_h, self.img_w)
        # [B, N, 2]
        xy = xy * max_length
        # 加回中心
        xy = xy + np.array([[[self.p_w/2, self.p_h/2]]])
        # 恢复原始 patch 局部坐标
        xy = xy - 0.5        

        return xy
    
    # 将patch的局部坐标投影到图像的全局作坐标
    # xy: [N, 2]
    # RT: [N, 2, 3]
    def proj_patch_to_img(self, xy, RT=None):
        max_length = max(self.img_h, self.img_w)
        hom_xy = self.mat2hom(xy + 0.5)
        proj_mat = np.array([[1, 0, -self.p_w/2],
                             [0, 1, -self.p_h/2]])
        # [N, 2]
        img_pix = (1/max_length * proj_mat @ hom_xy.T).T
       # 如果RT不是空
        if RT is not None:
            # [1, N, 3]
            hom_pix = self.mat2hom(img_pix)[None]
            img_pix = (RT @ hom_pix.transpose(0, 2, 1)).transpose(0, 2, 1)

        return img_pix
        
if __name__ == "__main__":
    my_test = EXP_Figure()
    plt.show()