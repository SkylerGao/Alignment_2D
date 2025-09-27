#pragma once
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

__global__ void Render_CUDA_FW(
    /////////////// 输入数据 ///////////////
    const int pix_numb_single,          // 单张图片的像素数量
    const int max_gs_in_tile,           // 每个tiles中高斯点的上限数量
    const int gs_numb,                  // 当前高斯群高斯点的数量
    const int* gs_ids_in_pix,           // 每个像素应对应的高斯球ID [batch_numb, pix_numb, max_gs_in_tile]
    const float2*  pix_xy,              // patch当前像素位置 [batch_numb, pix_numb, 2]
    const uint32_t*  thread_s,          // 渲染图片的起始 Thread ID
    const uint32_t*  thread_e,          // 渲染图片的终点 Thread ID 
    const float*  gs_conic_inv,         // 高斯球协方差矩阵逆矩阵[N, 3]
    const float*  gs_rgbs,              // 高斯椭球的颜色 [N, 3]
    const float*  bg_color,             // 背景颜色 
    const float2*  gs_pos,              // 高斯椭球的中心位置 [batch_numb, gs_numb, 2]
    const float*  gs_opacity,           // 高斯椭球的透明度  
    /////////////// 输出数据 ///////////////
    float*  out_color,                  // [numb_patch, pix_numb, 3]
    float*  pix_T                       // [numb_patch, pix_numb, 1]
);

__global__ void Render_CUDA_BW(
    /////////////// 输入数据 ///////////////
    const int pix_numb_single,          // 单张图片的像素数量
    const int total_gs_numb,            // 有效高斯点的数量
    const int max_gs_in_tile,           // 每个tiles中高斯点的上限数量
    const int* gs_ids_in_pix,           // 每个tiles中由近到远排序好的高斯球ID [batch_numb, tiles_numb, max_gs_in_tile]
    const float2*  pix_xy,              // patch当前像素位置 [batch_numb, pix_numb_single, 2]
    const uint32_t* thread_s,           // 渲染图片的起始 Thread ID
    const uint32_t* thread_e,           // 渲染图片的终点 Thread ID 
    const float*  gs_conic_inv,         // 高斯球协方差矩阵逆矩阵
    const float*  gs_rgbs,              // 高斯椭球的颜色
    const float*  bg_color,             // 背景颜色
    const float2*  gs_pos,              // 高斯椭球的中心位置
    const float*  gs_opacity,           // 高斯椭球的透明度
    const float*  in_final_T,           // 前向计算得到的累计透明度
    const float*  dL_dI,                // 输出的像素损失梯度
    
    /////////////// 输出数据 ///////////////
    float*  dL_dgrgb,                   // 损失函数对高斯椭球颜色的梯度
    float*  dL_dopa,                    // 损失函数对不透明度损失梯
    float2*  dL_dgxy,                   // 输出的像素对每个高斯2D均值位置
    float2*  dL_dpxy,                   // 输出的像素对每个像素位置
    float*  dL_dconic_inv               // 输出的像素对每个高斯2D协方差逆
);