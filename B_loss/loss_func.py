import torch
import torch.nn as nn

class Loss_Function(nn.Module):
    def __init__(self, system_info, tblogger=None):
        super(Loss_Function, self).__init__()
        self.system_info = system_info
        # L2损失
        self.loss_l2 = nn.MSELoss(reduction='mean')
        
    def forward(self, pd_rgbs, gt_rgbs):
        loss_final = self.loss_l2(pd_rgbs, gt_rgbs)
        return loss_final
