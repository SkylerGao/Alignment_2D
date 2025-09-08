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

        # # 对齐方式（默认是居中）
        # self.show_table.align["Name"] = "l"   # Name 左对齐
        # self.show_table.align["Score"] = "r"  # Score 右对齐

    # 生成渲染性能结果
    # img_pd: [[B, 3, H, W], [B, 3, H, W], ....]
    # img_gt: [B, 3, H, W]
    def generate_eval_results(self, img_pd, img_gt):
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
            # 添加进表格
            self.show_table.add_row([cur_step, f"{cur_psnr_score:.4f}", f"{cur_ssim_score:.4f}", f"{cur_lpips_score:.4f}", "-", "-"])
            # 保存分数
            psnr_score  += [cur_psnr_score]
            ssim_score  += [cur_ssim_score]
            lpips_score += [cur_lpips_score]

        ave_psnr = torch.tensor(psnr_score).mean()
        ave_ssim = torch.tensor(ssim_score).mean()
        ave_lpips = torch.tensor(lpips_score).mean()

        self.show_table.add_row(["AVE", f"{ave_psnr:.4f}", f"{ave_ssim:.4f}", f"{ave_lpips:.4f}", "-", "-"])

        print("\n", self.show_table)

        return psnr_score, ssim_score, lpips_score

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

    # def compute_ATE(gt, pred):
    #     """Compute RMSE of ATE
    #     Args:
    #         gt: ground-truth poses
    #         pred: predicted poses
    #     """
    #     errors = []

    #     for i in range(len(pred)):
    #         # cur_gt = np.linalg.inv(gt_0) @ gt[i]
    #         cur_gt = gt[i]
    #         gt_xyz = cur_gt[:3, 3] 

    #         # cur_pred = np.linalg.inv(pred_0) @ pred[i]
    #         cur_pred = pred[i]
    #         pred_xyz = cur_pred[:3, 3]

    #         align_err = gt_xyz - pred_xyz

    #         errors.append(np.sqrt(np.sum(align_err ** 2)))
    #     ate = np.sqrt(np.mean(np.asarray(errors) ** 2)) 
    #     return ate

    # def compute_R(gt, pred):
    #     """
    #     R_est, R_gt: numpy arrays of shape (N, 3, 3)
    #     Returns: mean rotation error in degrees
    #     """
    #     angle_errors = []
    #     for i in range(len(pred)):
    #         cur_gt = gt[i]
    #         gt_R = cur_gt[:3, :3] 

    #         cur_pred = pred[i]
    #         pred_R = cur_pred[:3, :3]

    #         R_err = pred_R @ gt_R.T
    #         trace = np.trace(R_err)
    #         cos_theta = np.clip((trace - 1) / 2.0, -1.0, 1.0)
    #         angle_rad = np.arccos(cos_theta)
    #         angle_deg = np.degrees(angle_rad)
    #         angle_errors.append(angle_deg)

    #     return np.mean(angle_errors)
