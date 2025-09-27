#pragma once
#include <stdio.h>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

__global__ void Process_GS_Classify(
    // 输入数据
    const int numb_gs,            // 所有高斯点的数量
    const int patch_numb,         // 所有Patch的数量
    const int tiles_nx,           // tiles水平方向的数量
    const int tiles_ny,           // tiles垂直方向的数量
    const float* tiles_x,         // tiles的水平中心坐标
    const float* tiles_y,         // tiles的垂直中心坐标
    const float2* gs_pos,         // 所有高斯点的位置
    //输出数据
    bool* gs_touched_patches,
    float* gs_in_tiles_x,
    float* gs_in_tiles_y
);

// // 处理高斯数据：计算每个高斯点的ID和半径
// __global__ void Process_GS_Radii(
//     //输入数据
//     const int gs_numb,                // 所有高斯点的数量
//     const float max_img_l,            // 图像长宽中较长的一边
//     const float* in_conic,           // 当前高斯椭球的协方差
//     //输出数据
//     float* gs_conic_inv,             // 当前高斯椭球的逆协方差
//     float* gs_radii                   // 当前高斯椭球的影响半径
// );

// // 处理高斯数据：计算每个像素由哪些高斯点影响
// // 线程数: 像素数量
// __global__ void Get_GS_ID_for_Render_CUDA(
//     // 输入数据
//     const int pix_numb_single,          // 单张图片像素数量
//     const int gs_numb,                  // 所有高斯点的数量
//     const uint32_t* block_s,            // 渲染图片的起始 Block ID
//     const uint32_t* block_e,            // 渲染图片的终点 Block ID
//     const uint32_t* thread_s,           // 渲染图片的起始 Thread ID
//     const uint32_t* thread_e,           // 渲染图片的终点 Thread ID
//     const int* gs_ids,                  // 所有高斯点的索引
//     const float2* gs_xy_all,            // 所有2D高斯椭球的中心位置
//     const float2* pc_xy,                // patches 里面当前的像素坐标
//     const float* gs_radii,              // 2D高斯椭球的影响半径
//     // 输出数据
//     int* pix_gs_ids                     // 每个高斯点渲染时候需要使用的高斯球ID索引
// );