#pragma once
#include <stdio.h>
#include <iostream>

// 初始化几何空间的缓存容器
void init_GPU_memory_CUDA(
    torch::Tensor& pix_xy,
    torch::Tensor& gs_pos,
    int img_h,
    int img_w,
    int patch_numb
);

// 处理高斯点的前置信息
torch::Tensor process_gs_for_render_CUDA(
    torch::Tensor& gs_pos,
    torch::Tensor& gs_conic,
    float max_img_l
);

// 判定每个像素涉及到哪些高斯点
torch::Tensor gs_index_for_render_CUDA(
    torch::Tensor& pix_xy,
    torch::Tensor& gs_pos,
    torch::Tensor& gs_conic,
    torch::Tensor& gs_ids
);

// 前向渲染计算过程
std::tuple<torch::Tensor, torch::Tensor> 
render_images_FW_CUDA(
        torch::Tensor& pix_xy,
        torch::Tensor& gs_pos,
        torch::Tensor& gs_conic,
        torch::Tensor& gs_rgb,
        torch::Tensor& gs_opa,
        torch::Tensor& bg_rgb
);

// 渲染反向传播计算过程
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> 
render_images_BW_CUDA(
        torch::Tensor& pix_xy,
        torch::Tensor& gs_pos,
        torch::Tensor& gs_conic,
        torch::Tensor& gs_rgb,
        torch::Tensor& gs_opa,
        torch::Tensor& bg_rgb,
        torch::Tensor& dL_dI,
        torch::Tensor& mark_gs_id,
        torch::Tensor& in_final_T
);