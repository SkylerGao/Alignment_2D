import yaml
import logging

import time

# 加载配置参数类
class Load_config():
    def __init__(self, args):
        # 读取终端输入的信息
        self.system_info = self.load_terminal(args)
        # 根据数据集读取不同的yaml配置文件
        self.system_info = self.load_yaml(self.system_info['cfg_file'])
        # 生成时间后缀，创建根目录以区别不同的训练实验
        nowtime = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        # 保存成项目的时间戳
        self.system_info["timestamp"] = nowtime

    # 读取终端信息函数
    def load_terminal(self, args):
        # 定义系统字典
        system_info={}
        # tensorboard 是否可用
        system_info['tb_available'] = args.tensorboard
        # 当前的数据集类型
        system_info['cfg_file'] = args.config

        return system_info
    
    # 读取yaml文件信息
    def load_yaml(self, yaml_path):
        # 读取yaml文件
        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg_info = yaml.load(f, Loader=yaml.FullLoader)

        # 读取不同类型的数据集
        if cfg_info["project"]["cfg_type"] == 'NeRF':
            self.system_info = self.load_NeRF(cfg_info)

        elif cfg_info["project"]["cfg_type"] == 'BARF':
            self.system_info = self.load_BARF(cfg_info)

        elif cfg_info["project"]["cfg_type"] == '3DGS':
            self.system_info = self.load_3DGS(cfg_info)
        
        elif cfg_info["project"]["cfg_type"] == 'ANGS':
            self.system_info = self.load_ANGS(cfg_info)

        else:
            print("Unsupport Data Type !!")
            exit()
        
        return self.system_info

    # 读取原始NeRF模式的参数
    def load_NeRF(self, cfg_info):
        logging.info("Current config: NeRF...")
        ######################## 运行信息 ########################
        self.system_info['cfg_type'] = cfg_info['project']['cfg_type']
        self.system_info['exp_name'] = cfg_info['project']['exp_name']
        self.system_info['source_path'] = cfg_info['project']['source_path']
        self.system_info['scene_name'] = cfg_info['project']['scene_name']
        self.system_info['out_path'] = cfg_info['project']['out_path']
        self.system_info['device'] = cfg_info['project']['device']
        self.system_info['video'] = cfg_info['project']['video']
        self.system_info['seed'] = cfg_info['project']['random_seed']

        ######################## 配置信息 ########################
        self.system_info['noise_mode'] = cfg_info['experiment']['noise_mode']
        self.system_info['total_step'] = cfg_info['experiment']['total_step']
        self.system_info['save_step'] = cfg_info['experiment']['save_step']
        self.system_info['patch_numb'] = cfg_info['experiment']['patch_numb']
        self.system_info['patch_h'] = cfg_info['experiment']['patch_h']
        self.system_info['patch_w'] = cfg_info['experiment']['patch_w']
        self.system_info['theta_min'] = cfg_info['experiment']['theta_min']
        self.system_info['theta_max'] = cfg_info['experiment']['theta_max']
        self.system_info['trans_min'] = cfg_info['experiment']['trans_min']
        self.system_info['trans_max'] = cfg_info['experiment']['trans_max']
        self.system_info['fix_first'] = cfg_info['experiment']['fix_first']
        self.system_info['box_colors'] = cfg_info['experiment']['box_colors']
        self.system_info['lr_rot'] = cfg_info['experiment']['lr_rot']
        self.system_info['lr_trans'] = cfg_info['experiment']['lr_trans']
        self.system_info['lr_mlp'] = cfg_info['experiment']['lr_mlp']
        
        ######################## 模型配置 ########################
        self.system_info['mlp_depth'] = cfg_info['model']['mlp_depth']
        self.system_info['mlp_width'] = cfg_info['model']['mlp_width']
        self.system_info['mlp_skip'] = cfg_info['model']['mlp_skip']
        self.system_info['in_freq'] = cfg_info['model']['in_freq']

        ######################## 自定义功能参数 ########################

        return self.system_info

    # 读取原始NeRF模式的参数
    def load_BARF(self, cfg_info):
        logging.info("Current config: BARF...")
        ######################## 运行信息 ########################
        self.system_info['cfg_type'] = cfg_info['project']['cfg_type']
        self.system_info['exp_name'] = cfg_info['project']['exp_name']
        self.system_info['source_path'] = cfg_info['project']['source_path']
        self.system_info['scene_name'] = cfg_info['project']['scene_name']
        self.system_info['out_path'] = cfg_info['project']['out_path']
        self.system_info['device'] = cfg_info['project']['device']
        self.system_info['video'] = cfg_info['project']['video']
        self.system_info['seed'] = cfg_info['project']['random_seed']

        ######################## 配置信息 ########################
        self.system_info['noise_mode'] = cfg_info['experiment']['noise_mode']
        self.system_info['total_step'] = cfg_info['experiment']['total_step']
        self.system_info['save_step'] = cfg_info['experiment']['save_step']
        self.system_info['patch_numb'] = cfg_info['experiment']['patch_numb']
        self.system_info['patch_h'] = cfg_info['experiment']['patch_h']
        self.system_info['patch_w'] = cfg_info['experiment']['patch_w']
        self.system_info['theta_min'] = cfg_info['experiment']['theta_min']
        self.system_info['theta_max'] = cfg_info['experiment']['theta_max']
        self.system_info['trans_min'] = cfg_info['experiment']['trans_min']
        self.system_info['trans_max'] = cfg_info['experiment']['trans_max']
        self.system_info['fix_first'] = cfg_info['experiment']['fix_first']
        self.system_info['box_colors'] = cfg_info['experiment']['box_colors']
        self.system_info['lr_rot'] = cfg_info['experiment']['lr_rot']
        self.system_info['lr_trans'] = cfg_info['experiment']['lr_trans']
        self.system_info['lr_mlp'] = cfg_info['experiment']['lr_mlp']
        self.system_info['barf_st'] = cfg_info['experiment']['barf_st']
        self.system_info['barf_ed'] = cfg_info['experiment']['barf_ed']

        ######################## 模型配置 ########################
        self.system_info['mlp_depth'] = cfg_info['model']['mlp_depth']
        self.system_info['mlp_width'] = cfg_info['model']['mlp_width']
        self.system_info['mlp_skip'] = cfg_info['model']['mlp_skip']
        self.system_info['in_freq'] = cfg_info['model']['in_freq']

        ######################## 自定义功能参数 ########################

        return self.system_info

    # 读取原始NeRF模式的参数
    def load_3DGS(self, cfg_info):
        logging.info("Current config: 3DGS...")
        ######################## 运行信息 ########################
        self.system_info['cfg_type'] = cfg_info['project']['cfg_type']
        self.system_info['exp_name'] = cfg_info['project']['exp_name']
        self.system_info['source_path'] = cfg_info['project']['source_path']
        self.system_info['scene_name'] = cfg_info['project']['scene_name']
        self.system_info['out_path'] = cfg_info['project']['out_path']
        self.system_info['device'] = cfg_info['project']['device']
        self.system_info['video'] = cfg_info['project']['video']
        self.system_info['seed'] = cfg_info['project']['random_seed']

        ######################## 配置信息 ########################
        self.system_info['noise_mode'] = cfg_info['experiment']['noise_mode']
        self.system_info['total_step'] = cfg_info['experiment']['total_step']
        self.system_info['density_step'] = cfg_info['experiment']['density_step']
        self.system_info['save_step'] = cfg_info['experiment']['save_step']
        self.system_info['patch_numb'] = cfg_info['experiment']['patch_numb']
        self.system_info['patch_h'] = cfg_info['experiment']['patch_h']
        self.system_info['patch_w'] = cfg_info['experiment']['patch_w']
        self.system_info['theta_min'] = cfg_info['experiment']['theta_min']
        self.system_info['theta_max'] = cfg_info['experiment']['theta_max']
        self.system_info['trans_min'] = cfg_info['experiment']['trans_min']
        self.system_info['trans_max'] = cfg_info['experiment']['trans_max']
        self.system_info['fix_first'] = cfg_info['experiment']['fix_first']
        self.system_info['box_colors'] = cfg_info['experiment']['box_colors']
        self.system_info['lr_rot'] = cfg_info['experiment']['lr_rot']
        self.system_info['lr_trans'] = cfg_info['experiment']['lr_trans']
        self.system_info['lr_rgb'] = cfg_info['experiment']['lr_rgb']
        self.system_info['lr_opa'] = cfg_info['experiment']['lr_opa']
        self.system_info['lr_conic'] = cfg_info['experiment']['lr_conic']
        self.system_info['lr_pos'] = cfg_info['experiment']['lr_pos']
        
        ######################## 模型配置 ########################
        self.system_info['gs_numb'] = cfg_info['model']['gs_numb']
        self.system_info['bg_color'] = cfg_info['model']['bg_color']
        self.system_info['update_step'] = cfg_info['model']['update_step']
        self.system_info['grad_t'] = cfg_info['model']['grad_t']
        self.system_info['radii_t'] = cfg_info['model']['radii_t']
        self.system_info['opa_t'] = cfg_info['model']['opa_t']

        ######################## 自定义功能参数 ########################
        self.system_info['use_ssim'] = cfg_info['custom']['use_ssim']
        self.system_info['r_ssim'] = cfg_info['custom']['r_ssim']

        return self.system_info

    # 读取原始NeRF模式的参数
    def load_ANGS(self, cfg_info):
        logging.info("Current config: ANGS...")
        ######################## 运行信息 ########################
        self.system_info['cfg_type'] = cfg_info['project']['cfg_type']
        self.system_info['exp_name'] = cfg_info['project']['exp_name']
        self.system_info['source_path'] = cfg_info['project']['source_path']
        self.system_info['scene_name'] = cfg_info['project']['scene_name']
        self.system_info['out_path'] = cfg_info['project']['out_path']
        self.system_info['device'] = cfg_info['project']['device']
        self.system_info['video'] = cfg_info['project']['video']
        self.system_info['seed'] = cfg_info['project']['random_seed']

        ######################## 配置信息 ########################
        self.system_info['noise_mode'] = cfg_info['experiment']['noise_mode']
        self.system_info['total_step'] = cfg_info['experiment']['total_step']
        self.system_info['density_step'] = cfg_info['experiment']['density_step']
        self.system_info['save_step'] = cfg_info['experiment']['save_step']
        self.system_info['patch_numb'] = cfg_info['experiment']['patch_numb']
        self.system_info['patch_h'] = cfg_info['experiment']['patch_h']
        self.system_info['patch_w'] = cfg_info['experiment']['patch_w']
        self.system_info['theta_min'] = cfg_info['experiment']['theta_min']
        self.system_info['theta_max'] = cfg_info['experiment']['theta_max']
        self.system_info['trans_min'] = cfg_info['experiment']['trans_min']
        self.system_info['trans_max'] = cfg_info['experiment']['trans_max']
        self.system_info['fix_first'] = cfg_info['experiment']['fix_first']
        self.system_info['box_colors'] = cfg_info['experiment']['box_colors']
        self.system_info['add_rot'] = cfg_info['experiment']['add_rot']
        self.system_info['add_trans'] = cfg_info['experiment']['add_trans']
        self.system_info['lr_rot'] = cfg_info['experiment']['lr_rot']
        self.system_info['lr_trans'] = cfg_info['experiment']['lr_trans']
        self.system_info['lr_rgb'] = cfg_info['experiment']['lr_rgb']
        self.system_info['lr_opa'] = cfg_info['experiment']['lr_opa']
        self.system_info['lr_conic'] = cfg_info['experiment']['lr_conic']
        self.system_info['lr_pos'] = cfg_info['experiment']['lr_pos']
    
        ######################## 模型配置 ########################
        self.system_info['gs_numb'] = cfg_info['model']['gs_numb']
        self.system_info['bg_color'] = cfg_info['model']['bg_color']
        self.system_info['update_step'] = cfg_info['model']['update_step']
        self.system_info['grad_t'] = cfg_info['model']['grad_t']
        self.system_info['radii_t'] = cfg_info['model']['radii_t']
        self.system_info['opa_t'] = cfg_info['model']['opa_t']

        ######################## 自定义功能参数 ########################
        self.system_info['use_ssim'] = cfg_info['custom']['use_ssim']
        self.system_info['r_ssim'] = cfg_info['custom']['r_ssim']
        self.system_info['svd_st'] = cfg_info['custom']['svd_st']
        self.system_info['svd_ed'] = cfg_info['custom']['svd_ed']
        self.system_info['svd_fh'] = cfg_info['custom']['svd_fh']

        return self.system_info