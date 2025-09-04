#pragma once
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

__global__ void Render_CUDA_FW(
    /////////////// 输入数据 ///////////////
    const uint32_t __restrict__ batch_pix_numb,     // 像素数量
    const uint32_t __restrict__ total_gs_numb,      // 所有高斯点的数量
    const float2* __restrict__ pix_xy,              // patch当前像素位置
    const uint32_t* __restrict__ pix_gs_ids,        // 每颗像素对应的渲染需要的高斯球
    const float3* __restrict__ gs_conic_inv,        // 高斯球协方差矩阵逆矩阵
    const float3* __restrict__ gs_rgbs,             // 高斯椭球的颜色
    const float3* __restrict__ bg_color,            // 背景颜色
    const float2* __restrict__ gs_xy,               // 高斯椭球的中心位置
    const float* __restrict__ gs_opacity,           // 高斯椭球的透明度
    
    /////////////// 输出数据 ///////////////
    float3* __restrict__ out_color,
    float* __restrict__ our_final_T
);

__global__ void  Render_CUDA_BW(
    /////////////// 输入数据 ///////////////
    const uint32_t __restrict__ batch_pix_numb,     // 像素数量
    const uint32_t __restrict__ total_gs_numb,      // 所有高斯点的数量
    const float2* __restrict__ pix_xy,              // patch当前像素位置
    const uint32_t* __restrict__ pix_gs_ids,        // 每颗像素对应的渲染需要的高斯球
    const float3* __restrict__ gs_conic_inv,        // 高斯球协方差矩阵逆矩阵
    const float3* __restrict__ gs_rgbs,             // 高斯椭球的颜色
    const float3* __restrict__ bg_color,            // 背景颜色
    const float2* __restrict__ gs_xy,               // 高斯椭球的中心位置
    const float* __restrict__ gs_opacity,           // 高斯椭球的透明度
    const float* __restrict__ in_final_T,           // 前向计算得到的累计透明度
    const float3* __restrict__ dL_dI,               // 输出的像素损失梯度
    
    /////////////// 输出数据 ///////////////
    float3* __restrict__ dL_dgrgb,            // 损失函数对高斯椭球颜色的梯度
    float* __restrict__ dL_dopa,              // 损失函数对不透明度损失梯
    float2* __restrict__ dL_dgxy,             // 输出的像素对每个高斯2D均值位置
    float2* __restrict__ dL_dpxy,             // 输出的像素对每个像素位置
    float3* __restrict__ dL_dconic_inv        // 输出的像素对每个高斯2D协方差逆
);