import torch
import logging

class Align_Optimizer(object):
    def __init__(self, system_info):
        self.system_info = system_info
        
    # 为不同参数分配优化参数
    def generate_optimizer_NeRF(self, model, lie_groups):
        logging.info("Optimizer Type: NeRF ... ")
        # 获取参数
        self.mlp_lr = self.system_info["lr_mlp"]
        model_params = []
        # 模型参数
        for name, param in model.named_parameters():
            model_params.append(param)
        param_groups =  [{'params': model_params, 'lr': self.mlp_lr, "name": "nerf_mlp"}]
        param_groups += lie_groups
        optimizer = torch.optim.Adam(param_groups, eps=1e-15)

        return optimizer

    # 为不同参数分配优化参数
    def generate_optimizer_BARF(self, model, lie_groups):
        logging.info("Optimizer Type: BARF ... ")
        # 获取参数
        self.mlp_lr = self.system_info["lr_mlp"]
        model_params = []
        # 模型参数
        for name, param in model.named_parameters():
            model_params.append(param)
        param_groups =  [{'params': model_params, 'lr': self.mlp_lr, "name": "nerf_mlp"}]
        param_groups += lie_groups
        optimizer = torch.optim.Adam(param_groups, eps=1e-15)

        return optimizer
    
    # 为不同参数分配优化参数
    def generate_optimizer_GS(self, model, lie_groups):
        logging.info("Optimizer Type: 3DGS ... ")
        # 获取参数
        self.lr_pos = self.system_info['lr_pos']
        self.lr_rgb = self.system_info['lr_rgb']
        self.lr_opa = self.system_info['lr_opa']
        self.lr_conic = self.system_info['lr_conic']
        # 模型参数
        param_groups =  [{'params': model.gs_position, 'lr': self.lr_pos, "name": "gs_pos"},
                         {'params': model.gs_color, 'lr': self.lr_rgb, "name": "gs_rgb"},
                         {'params': model.gs_opacity, 'lr': self.lr_opa, "name": "gs_opa"},
                         {'params': model.gs_covariance, 'lr': self.lr_conic, "name": "gs_covariance"}]

        param_groups += lie_groups
        optimizer = torch.optim.Adam(param_groups, eps=1e-15)

        return optimizer

    # 为不同参数分配优化参数
    def generate_optimizer_ENGS(self, model, lie_groups):
        logging.info("Optimizer Type: ENGS ... ")
        # 获取参数
        self.lr_pos = self.system_info['lr_pos']
        self.lr_rgb = self.system_info['lr_rgb']
        self.lr_opa = self.system_info['lr_opa']
        self.lr_conic = self.system_info['lr_conic']
        # 模型参数
        param_groups =  [{'params': model.gs_position, 'lr': self.lr_pos, "name": "gs_pos"},
                         {'params': model.gs_color, 'lr': self.lr_rgb, "name": "gs_rgb"},
                         {'params': model.gs_opacity, 'lr': self.lr_opa, "name": "gs_opa"},
                         {'params': model.gs_covariance, 'lr': self.lr_conic, "name": "gs_covariance"}]

        param_groups += lie_groups
        optimizer = torch.optim.Adam(param_groups, eps=1e-15)

        return optimizer