import torch
import math
import logging

import torch.nn.functional as F

from tqdm import tqdm

# 定义一个对patch操作的类方法, 所有模式下的通用计算操作
class Patch_Func:
    
    @classmethod
    # 对整幅图中的像素进行[-1,1]的归一化
    def get_normalized_pixel_grid(cls, img_h, img_w):
        y_range = ((torch.arange(img_h, dtype=torch.float32) + 0.5) / img_h * 2 - 1) * (img_h / max(img_h, img_w))
        x_range = ((torch.arange(img_w, dtype=torch.float32) + 0.5) / img_w * 2 -1 ) * (img_w / max(img_h, img_w))
        x_grid, y_grid = torch.meshgrid(x_range, y_range, indexing='xy') # [H,W]
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).reshape(-1,2)[None] # [1,HW,2]

        return xy_grid
    
    @classmethod
    # # 生成标准截取区域的索引坐标 [B,HW,2], 对剪裁区域中的像素进行[-1,1]的归一化
    def get_normalized_pixel_rect_crop(cls, img_h, img_w, p_h, p_w, p_n):
        # 以中心区域为裁剪起始点
        y_crop = torch.tensor([img_h//2- p_h//2, img_h//2 + p_h//2])+0.5
        x_crop = torch.tensor([img_w//2- p_w//2, img_w//2 + p_w//2])+0.5
        # 转为图像坐标索引
        y_range = torch.arange(y_crop[0], y_crop[1]) - img_h/2
        x_range = torch.arange(x_crop[0], x_crop[1]) - img_w/2
        y_range = (y_range / img_h) * (img_h / (max(img_h, img_w))) 
        x_range = (x_range / img_w) * (img_w / (max(img_h, img_w)))
        # 取四个顶点
        y_crop, x_crop = y_range[[0, -1]], x_range[[0, -1]]
        # 生成四个顶点归一化坐标
        x, y = torch.meshgrid([x_crop, y_crop], indexing='xy')
        # [1, 4, 2]，顺序:[左上，右上，左下，右下]，格式:[x,y](w,h)
        # 此处坐标定义和torch.nn.functional.grid_sample相同，左上角是[-1,-1]索引，右下角是[1,1]索引
        xy_corners = torch.cat([x.reshape(-1, 1), y.reshape(-1, 1)], dim=1)[None, ...]
        # 生成坐标, 注意索引类型是 xy
        x_grid, y_grid = torch.meshgrid([x_range, y_range], indexing='xy')
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).reshape(-1,2) # [HW,2]
        xy_grid = xy_grid.repeat(p_n, 1, 1) # [B,HW,2]        
        # 图像坐标系中间区域的索引
        return xy_corners, xy_grid 

    @classmethod
    # 在sl空间生成随机扰动的坐标数据
    def generate_random_rigid_perturbation(cls, xy_corners, xy_grid, r_min, r_max, t_min, t_max, img_h, img_w, p_n, fix_first):
        rigid_pert_all = []
        if (r_min < -180.) or (r_max > 180):
            logging.info("Theta Param Out of Range [-180.0, +180.0] !!!")
            exit()
        if (t_min < -1.0) or (t_max > 1.0):
            logging.info("Trans Param Out of Range [-1.0, +1.0] !!!")
        # 将r从角度转换为弧度
        r_min = cls.degree2rad(r_min)
        r_max = cls.degree2rad(r_max)
        # 循环生成扰动坐标
        # 初始化进度条
        progress_bar = tqdm(total = p_n, desc='Generating Rigid Noise:', 
                            bar_format='{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt} {postfix}]', ncols=80)
        for i in range(p_n):
            # 二维旋转R的构造数据
            warp_pert_theta = torch.zeros([1]).uniform_(r_min, r_max)
            # 二维旋转T的构造数据   
            warp_pert_tt = torch.zeros([2]).uniform_(t_min, t_max)
            # 合并所有数据, 先平移后旋转
            warp_pert_cur = torch.cat([warp_pert_tt, warp_pert_theta], dim=0)
            # 如果生成的数据不在图像内，就重新生成，直到满足条件为止
            while not cls.check_corners_in_range(xy_corners, warp_pert_cur, img_h, img_w):
                warp_pert_theta = torch.zeros([1]).uniform_(r_min, r_max)
                warp_pert_tt = torch.zeros([2]).uniform_(t_min, t_max)
                warp_pert_cur = torch.cat([warp_pert_tt, warp_pert_theta], dim=0)
            # 满足条件的参数存入容器
            rigid_pert_all += [torch.cat([warp_pert_tt, warp_pert_theta])]
            # 更新进度条
            progress_bar.update()
        # 合并生成数据
        rigid_pert_all = torch.stack(rigid_pert_all, dim=0)
        # 固定第一项，不进行单应变换，和剪裁区域相同
        if fix_first:
            rigid_pert_all[0] = torch.zeros([3])
        # 对剪裁区域坐标进行变换
        xy_grid_warp_norm = cls.warp_grid_rigid(xy_grid, rigid_pert_all)
        xy_corn_warp_norm = cls.warp_grid_rigid(xy_corners, rigid_pert_all)

        return xy_corn_warp_norm, xy_grid_warp_norm, rigid_pert_all

    @classmethod
    # 从图像中按照指定区域截取像素
    def cut_regions_from_images(cls, img_tensor, xy_grid_norm, p_h, p_w, img_h, img_w, p_n):
        # 原图复制5份,[5, 3, 360, 480]
        batch_imgs = img_tensor.repeat(p_n, 1, 1, 1)
        # 调整格式, [5, p_h, p_w, 2]
        ind_norm = xy_grid_norm.reshape(p_n, p_h, p_w, -1)
        ind_norm = torch.stack([ind_norm[..., 0] * max(img_h, img_w) / img_w,
                                ind_norm[..., 1] * max(img_h, img_w) / img_h], dim=-1)
        
        # 按照指定坐标在原图像里截取区域 # [N, 3, 1, X]
        regions_cutted = F.grid_sample(batch_imgs, ind_norm, mode='bilinear', align_corners=False)

        return regions_cutted

    # @classmethod
    # # 将归一化坐标[-1, 1]恢复成图像坐标
    # def recover_norm2std_pix(cls, norm_grids, img_h, img_w, p_n):
    #     # 归一化图像坐标系转到标准图像坐标系
    #     xy_grid_img =  torch.stack([norm_grids[...,0] * max(img_h, img_w) / img_w,
    #                                 norm_grids[...,1] * max(img_h, img_w) / img_h], dim=-1)
    #     # 从图像坐标系转到像素坐标系
    #     xy_grid_pix = corners_all[...,0] = (corners_all[...,0]/self.w*max(self.h,self.w)+1)/2*self.w-0.5

    #     return regions_cutted
    
    @staticmethod
    def check_corners_in_range(corners, warp_pert, img_h, img_w): 
        # 根据生成的数据随机对四个顶点进行单应变换
        corners_all = Patch_Func.warp_grid_rigid(corners, warp_pert)
        # 将归一化的坐标恢复成图像坐标系下的坐标
        # 像素坐标 = 当前归一化坐标*比例系数*图像边长+图像边长/2-0.5
        x_cord = corners_all[..., 0] * (max(img_h, img_w) / img_w) * img_w + img_w/2 - 0.5
        y_cord = corners_all[..., 1] * (max(img_h, img_w) / img_h) * img_h + img_h/2 - 0.5
        
        return (0<=x_cord).all() and (x_cord<img_w).all() and (0<=y_cord).all() and (y_cord<img_h).all()
    
    @staticmethod
    def degree2rad(in_degree):
        return in_degree * math.pi / 180.

    @staticmethod
    def warp_grid_rigid(xy_grid, rigid_pert):
        tt, rr = rigid_pert.split([2,1], dim=-1)
        rot_mat = Patch_Func.so2_to_SO2(rr)
        # 单映变换
        # [N, X, 2]
        rot_grid = xy_grid @ rot_mat.transpose(-2,-1)
        batch = rot_grid.shape[0]
        tt = tt.reshape(batch, 1, -1)
        grid_final = rot_grid + tt

        return grid_final
    
    @staticmethod
    def so2_to_SO2(theta): # [...,1]
        thetax = torch.stack([torch.cat([theta.cos(),-theta.sin()],dim=-1),
                              torch.cat([theta.sin(),theta.cos()],dim=-1)],dim=-2)
        R = thetax
        return R

    @staticmethod
    def se2_to_SE2(shift, theta): # [...,3]

        def taylor_A(x,nth=10):
            # Taylor expansion of sin(x)/x
            ans = torch.zeros_like(x)
            denom = 1.
            for i in range(nth+1):
                if i>0: denom *= (2*i)*(2*i+1)
                ans = ans+(-1)**i*x**(2*i)/denom
            return ans
    
        def taylor_B(x,nth=10):
            # Taylor expansion of (1-cos(x))/x
            ans = torch.zeros_like(x)
            denom = 1.
            for i in range(nth+1):
                denom *= (2*i+1)*(2*i+2)
                ans = ans+(-1)**i*x**(2*i+1)/denom
            return ans
    
        A = taylor_A(theta)
        B = taylor_B(theta)
        V = torch.stack([torch.cat([A,-B],dim=-1),
                         torch.cat([B,A],dim=-1)],dim=-2)
        R = Patch_Func.so2_to_SO2(theta)
        Rt = torch.cat([R, V@shift[...,None]],dim=-1)
        
        return Rt