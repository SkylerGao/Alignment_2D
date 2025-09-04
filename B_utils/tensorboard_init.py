import os
import shutil 

from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

class Tensorboard_config():
    def __init__(self, sys_param):
        # 数据的名称
        self.scene_name = sys_param['scene_name']
        self.out_path = sys_param['out_path']
        self.timestamp = sys_param['timestamp']
        if sys_param['tb_available']:
            self.save_pth = os.path.join(Path(self.out_path), Path(self.scene_name + "_" + self.timestamp), Path("tensorboard"))
            os.makedirs(self.save_pth, exist_ok=True)
            self.tblogger = SummaryWriter(self.save_pth)
        else:
            self.tblogger = None
        
    def add_scalar(self, *args, **kwargs):
        self.tblogger.add_scalar(*args, **kwargs)