#pragma once
#include <stdio.h>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

// 处理高斯点, 计算每个高斯点的分类
__global__ void Process_GS_Classify(
    // 输入数据
    const int numb_gs,            // 所有高斯点的数量
    const int numb_patch,         // 所有Patch的数量
    const int p_h,                // patch 的高 
    const int p_w,                // patch 的宽
    const int tiles_nx,           // tiles 水平方向的数量
    const int tiles_ny,           // tiles 垂直方向的数量
    const float* tiles_x,         // tiles 的水平中心坐标
    const float* tiles_y,         // tiles 的垂直中心坐标
    const float2* gs_in_patch,    // 所有高斯点的位置
    //输出数据
    int* gs_infos                 // tensor尺寸[gs_numb, patch_numb, 2]
);

// 处理高斯数据：计算每个高斯点的ID和半径
__global__ void Process_GS_Radii(
    //输入数据
    const int gs_numb,                // 所有高斯点的数量
    const float max_img_l,            // 图像长宽中较长的一边
    const float* in_conic,           // 当前高斯椭球的协方差
    //输出数据
    float* gs_conic_inv,             // 当前高斯椭球的逆协方差
    float* gs_radii                   // 当前高斯椭球的影响半径
);

__global__ void Statistic_GS_in_Tiles(
    //输入数据
    const int gs_numb,
    const int patch_numb,
    const int numb_tiles,
    const int* gs_in_tiles,        
    //输出数据
    int* numb_gs_in_tiles
);

__global__ void Statistic_ID_in_Tiles(
    //输入数据
    const int gs_numb,
    const int patch_numb,
    const int numb_tiles,
    const int max_numb,
    const int* gs_in_tiles,
    const int* gs_squ_ids,
    int* counter,
    //输出数据
    int* id_gs_in_tiles
);

__global__ void Generate_Dist_and_ID_in_Tiles(
    //输入数据
    const int max_numb,
    const int tiles_numb,
    const int* gs_id_in_tiles,
    const float2* gs_proj_pos,
    const float2* tiles_center,
    // 输出数据
    int* gs_id_buffer,
    float* gs_dist_buffer
);

__global__ void Generate_Dist_and_ID_in_Pix(
    //输入数据
    const int cat_max_numb,
    const int pix_numb_single,
    const int tiles_numb,
    const int* gs_id_in_tiles,
    const int* tiles_grids,
    const uint32_t* thread_s,           // 渲染图片的起始 Thread ID
    const uint32_t* thread_e,           // 渲染图片的终点 Thread ID
    const float2* gs_proj_pos,
    const float2* pix_grids,
    // 输出数据
    int* gs_id_buffer,
    float* gs_dist_buffer
);

__global__ void Broadcast_ID_to_All(
    //输入数据
    const int pix_numb_single,          // 单张图片的像素数量
    const int max_numb,                 // 每个像素点分配的最大高斯点数量
    const int tx_numb,                  // x方向tile数量
    const int ty_numb,                  // y方向tile数量
    const uint32_t* thread_s,           // 渲染图片的起始 Thread ID
    const uint32_t* thread_e,           // 渲染图片的终点 Thread ID
    const float* ruler_x,
    const float* ruler_y, 
    const float2* patch_grids,          // 渲染图片的终点 Thread ID
    const int* sorted_id_in_tiles,
    // 输出数据
    int* gs_ids_in_pix
);

// 合并tiles的的信息，吸收pad
__global__ void Cat_GS_for_Tiles(
    //输入数据
    const int max_numb,                 // 每个像素点分配的最大高斯点数量
    const int max_cat_numb,             // 合并周围pad后每个像素点分配的最大高斯数量
    const int tiles_numb,               // 一共包含的tiles数量
    const int pad_tiles_numb,           // 添加pad后一共包含的tiles数量
    const int tx_numb,                  // x方向tile数量
    const int ty_numb,                  // y方向tile数量
    const int numb_pad,                 // 指定的pad数量
    const int* gs_id_in_tiles,          // 每个tiles中的高斯ID，包含pad信息 [patch, pad_tiles_numb, max_numb]
    // 输出数据
    int* cat_id_in_tiles                // cat_id_in_tiles: [cur_patch, tiles_numb, max_numb*(2*pad_numb + 1)**2]
);