#pragma once
#include <cstdint>
#include <torch/torch.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

// 定义结构体, 存储计算需要的显存信息
struct GS_State
{
    // 前向计算数据
    torch::Tensor gs_conic_inv;         // 2D 协方差逆矩阵
    torch::Tensor gs_radii;             // 2D 高斯影响的最大半径
    torch::Tensor pix_rgb;              // 最终渲染出图片的RGB颜色
    torch::Tensor pix_T;                // 前向传播计算得到的最终不透明度，做梯度反传时需要使用
    torch::Tensor pix_gs_ids;           // 每个像素渲染的时候需要使用的高斯球ID；
    
    // 反向传播
    torch::Tensor bd_dL_dconic_inv;       // 输出的像素对每个高斯2D协方差逆
    torch::Tensor bd_dL_dgrgb;            // 损失函数对高斯椭球颜色的梯度
    torch::Tensor bd_dL_dgxy;             // 输出的像素对每个高斯2D均值位置
    torch::Tensor bd_dL_dpxy;             // 输出的像素对像素位置的梯度
    torch::Tensor bd_dL_dopa;             // 损失函数对不透明度损失梯
};

GS_State Init_GPU_Memory_FW_CUDA(
    int numb_gs, 
    int numb_pix, 
    int numb_gs_max,
    int patch_numb
);

GS_State Init_GPU_Memory_BW_CUDA(
    int numb_gs, 
    int numb_pix,
    int patch_numb
);

std::tuple<dim3, dim3> Init_GPU_Array_CUDA(
    const int img_h, 
    const int img_w, 
    const int img_numb
);