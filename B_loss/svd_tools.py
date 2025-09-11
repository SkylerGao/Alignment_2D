import torch
import math

class Energy_SVD(object):
    def __init__(self, system_info, gt_images):
        # 读取系统参数
        self.system_info = system_info
        # 保存图片的间隔
        self.save_step = self.system_info["save_step"]
        # patch数量
        self.patch_numb = self.system_info["patch_numb"]
        # 设备
        self.device = self.system_info["device"]
        # svd开始和终止的百分比
        self.svd_st = self.system_info['svd_st']
        self.svd_ed = self.system_info['svd_ed']
        self.svd_fh = self.system_info['svd_fh']
        # 真值图片数据 [B, 3, H, W]
        self.gt_images = gt_images.to(self.device)
        self.img_h, self.img_w = self.gt_images.shape[2], self.gt_images.shape[3]
        # 需要保持的前N个等级
        self.keep_lv = 1
        # 需要渐进学习的top_k能量等级
        self.top_lv = 15
        # log模式下的一些超参数，控制Log曲线的陡峭和增长程度
        self.log_x_s = 0.5
        self.log_x_e = 255.0
        # log数值
        self.log_min = math.log10(self.log_x_s)
        self.log_max = math.log10(self.log_x_e)
        #  进行图像的SVD分解，拆分成三个部分
        self.bU_all, self.bS_all, self.bVt_all = self.svd_decompose()

    # 计算SVD分解
    # gt_images: [B, 3, h, w]
    def svd_decompose(self):
        # bU: [B, 3, H, W]
        # bS: [B, 3, H]
        # bVt: [B, 3, H, W]
        bU, bS, bVt = torch.linalg.svd(self.gt_images, full_matrices=False)
        
        return bU, bS, bVt

    # 根据step_r生成权重, mode有两种，cos和log
    # keep_lv, range_lv int整数
    def generate_radio_weights(self, step_r, keep_lv, range_lv, mode="cos"):
        # svd其实和终止的百分比
        alpha = torch.tensor((step_r-self.svd_st)/(self.svd_ed-self.svd_st), device=self.device) * range_lv
        # 等级
        rank_main = torch.arange(range_lv, dtype=torch.float32, device=self.device)
        # [range_k]
        main_w = ((1-(alpha-rank_main).clamp_(min=0,max=1).mul_(math.pi).cos_())/2)
        # 奇异值的总数量最多和短边一直
        cat_w = torch.zeros([min(self.img_h, self.img_w)], device=self.device)
        # 保留指定等级的lv
        cat_w[:keep_lv] = 1.0
        # lv1-lvn
        cat_w[keep_lv:(range_lv + keep_lv)] = main_w

        noise_w = (step_r - self.svd_ed) / (self.svd_fh - self.svd_ed)
        log_noise_inx = noise_w * (self.log_x_e - self.log_x_s) + self.log_x_s
        log_noise_w = torch.log10(torch.tensor([log_noise_inx], device=self.device))
        noise_w = (log_noise_w - self.log_min) / (self.log_max - self.log_min)
        
        # 如果增量阶段已过
        if cat_w.sum() >= (range_lv + keep_lv):
            mask_noise = torch.ones([self.img_h - range_lv - keep_lv], device=self.device)
            mask_noise = mask_noise * noise_w
            cat_w[(range_lv + keep_lv):] = mask_noise.clamp(min=0,max=1)

        # [min(img_h, img_w)]
        return cat_w
    
    # 生成控制图像
    def energy_control_images(self, step_r):
        # 计算当前的能量等级权重
        # [min(img_h, img_w)]
        energy_weights = self.generate_radio_weights(step_r, self.keep_lv, self.top_lv, mode="cos")
        # 恢复成分 [H]
        w_bU  = self.bU_all  * energy_weights[None, None, None, :]
        w_bS  = self.bS_all  * energy_weights[None, None]
        w_bVt = self.bVt_all * energy_weights[None, None, :, None]
        # 真值图像
        # [N, 3, H, W]
        control_images = w_bU @ torch.diag_embed(w_bS) @ w_bVt
        control_images = control_images.clamp(min=0.0, max=1.0)
        # # [N, 3, H, W]
        # control_images = control_images.reshape(2, 3, -1).permute(0, 2, 1)

        return control_images
