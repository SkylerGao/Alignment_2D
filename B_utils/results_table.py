import torch
import lpips
import warnings

from prettytable import PrettyTable
from .pohsun_ssim import pytorch_ssim

class Evaluate_Table(object):
    def __init__(self, system_info):
        # 读取系统参数
        self.system_info = system_info
        # 初始化表格
        self.show_table = PrettyTable()
        # 保存图片的间隔
        self.save_step = self.system_info["save_step"]
        # patch数量
        self.patch_numb = self.system_info["patch_numb"]
        # 设备
        self.device = self.system_info["device"]
        # 表格抬头
        self.show_table.field_names = ["STEP", "PSNR", "SSIM", "LPIPS", "ROT", "TRANS"]
        # 初始化lpips
        # 抑制警告
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            self.lpips_loss = lpips.LPIPS(net="alex").to(self.device)
        
    # 生成渲染性能结果
    # img_pd: [[B, 3, H, W], [B, 3, H, W], ....]
    # img_gt: [B, 3, H, W]
    def eval_render(self, img_pd, img_gt):
        # 需要循环的轮数
        rounds = len(img_pd)
        # 缓存容器
        ssim_score = []
        lpips_score = []
        psnr_score = []
        # 循环计算每次保存的结果
        for ii in range(rounds):
            psnr_temp = 0.
            ssim_temp = 0.
            lpips_temp = 0.
            # [B, 3, H, W]
            cur_batch_pd = img_pd[ii]
            # 计算参数
            for jj in range(self.patch_numb):
                batch_psnr_score = self.psnr_score(cur_batch_pd[jj], img_gt[jj])
                batch_ssim_score = self.ssim_score(cur_batch_pd[jj], img_gt[jj])
                batch_lpips_score = self.lpips_score(cur_batch_pd[jj], img_gt[jj])
                # 累加分数
                psnr_temp += batch_psnr_score
                ssim_temp += batch_ssim_score
                lpips_temp += batch_lpips_score
            # 平均值
            cur_psnr_score = psnr_temp/self.patch_numb
            cur_ssim_score = ssim_temp/self.patch_numb
            cur_lpips_score = lpips_temp/self.patch_numb
            cur_step = ii*self.save_step
            # 数据格式转换
            cur_psnr_score = float(cur_psnr_score)
            cur_ssim_score = float(cur_ssim_score)
            cur_lpips_score = float(cur_lpips_score)
            # 保存分数
            psnr_score  += [cur_psnr_score]
            ssim_score  += [cur_ssim_score]
            lpips_score += [cur_lpips_score]
        
        ave_psnr = torch.tensor(psnr_score).mean()
        ave_ssim = torch.tensor(ssim_score).mean()
        ave_lpips = torch.tensor(lpips_score).mean()
        
        psnr_score += [float(ave_psnr)]
        ssim_score += [float(ave_ssim)]
        lpips_score += [float(ave_lpips)]

        return psnr_score, ssim_score, lpips_score

    # 生成刚体估计性能评估
    def eval_rigid(self, rot_pd, trans_pd, rot_gt, trans_gt):
        # 计算误差 [N+1] 的列表
        ate_loss = self.compute_ATE(trans_pd, trans_gt)
        rot_loss = self.compute_ROT(rot_pd, rot_gt)
        
        return ate_loss, rot_loss

    @torch.no_grad()
    def ssim_score(self, image_pred, image_gt):
        image_pred = image_pred.unsqueeze(0)
        image_gt = image_gt.unsqueeze(0)
        ssim = pytorch_ssim.ssim(image_pred, image_gt).item()
        return ssim
    
    @torch.no_grad()
    def lpips_score(self, image_pred, image_gt):
        lpips_value = self.lpips_loss(image_pred*2-1, image_gt*2-1).item()
        return lpips_value

    @torch.no_grad()
    def psnr_score(self, image_pred, image_gt, valid_mask=None, reduction='mean'):
        def mse(image_pred, image_gt, valid_mask=None, reduction='mean'):
            value = (image_pred-image_gt)**2
            if valid_mask is not None:
                value = value[valid_mask]
            if reduction == 'mean':
                return torch.mean(value)
            return value
        return -10*torch.log10(mse(image_pred, image_gt, valid_mask, reduction))

    @torch.no_grad()
    def compute_ATE(self, trans_pd, trans_gt):
        errors = []
        for i in range(trans_gt.shape[0]):
            gt_xyz = trans_gt[i]   # [B, 2] 
            pred_xyz = trans_pd[i] # [B, 2] 
            align_err = gt_xyz - pred_xyz
            single_error = torch.sqrt(torch.sum(align_err ** 2))
            errors.append(float(single_error))
        # 合并
        ave_ate = torch.sqrt(torch.mean(torch.tensor(errors) ** 2))
        errors += [float(ave_ate)]

        return errors

    @torch.no_grad()
    def compute_ROT(self, rot_pd, rot_gt):
        angle_errors = []
        for i in range(rot_gt.shape[0]):
            gt_R = rot_gt[i] # [B, 2, 2]
            pd_R = rot_pd[i] # [B, 2, 2]
            R_err = pd_R @ gt_R.permute(0, 2, 1) # [B, 2, 2]
            trace = R_err[:, 0, 0] + R_err[:, 1, 1] # [B]
            # 注意2D和3D空间的公式不同
            cos_theta = torch.clip(trace / 2.0, -1.0, 1.0)
            angle_rad = torch.arccos(cos_theta) # [B]
            angle_deg = angle_rad * 180.0 / torch.pi # [B]
            angle_errors.append(float(angle_deg.mean()))
        ave_rot = torch.mean(torch.tensor(angle_errors))
        angle_errors += [float(ave_rot)]

        return angle_errors
