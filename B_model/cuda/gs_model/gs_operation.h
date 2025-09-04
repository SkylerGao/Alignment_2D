#pragma once
#include <stdio.h>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

// 处理高斯数据：计算每个高斯点的ID和半径
__global__ void Process_GS(
    //输入数据
    const uint32_t total_gs_numb,     // 所有高斯点的数量
    float max_img_l,                  // 图像长宽中较长的一边
    const float3* in_conic,           // 当前高斯椭球的协方差
    //输出数据
    float3* gs_conic_inv,             // 当前高斯椭球的逆协方差
    float* gs_radii                   // 当前高斯椭球的影响半径
);

// 处理高斯数据：计算每个像素由哪些高斯点影响
// 线程数: 像素数量
__global__ void Get_GS_ID_for_Render_CUDA(
    // 输入数据
    const uint32_t batch_pix_numb,      // 输入点云的数量
    const uint32_t numb_gs,             // 所有高斯点的数量
    const uint32_t* gs_ids,             // 所有高斯点的索引
    const float2* gs_xy_all,            // 所有2D高斯椭球的中心位置
    const float2* pc_xy,                 // patches 里面当前的像素坐标
    const float* gs_radii,              // 2D高斯椭球的影响半径
    // 输出数据
    uint32_t* pix_gs_ids                // 每个高斯点渲染时候需要使用的高斯球ID索引
);