import torch
from prettytable import PrettyTable

class Evaluate_Table(object):
    def __init__(self, system_info):
        # 读取系统参数
        self.system_info = system_info
        # 初始化表格
        self.show_table = PrettyTable()
        # patch数量
        self.patch_numb = self.system_info["patch_numb"]
        # 表格抬头
        self.show_table.field_names = ["STEP", "PSNR", "SSIM", "LPIPS", "ROT", "TRANS"]
        
    def pass_wsd(self):
        pass

