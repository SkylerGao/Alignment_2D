#pragma once
#include <stdio.h>
#include <iostream>

// 输入初始高斯点位置和图片的锚点位置
// 计算anchors并进行分类
void gen_anchors_for_patches(
    ////////////////////////////
    // 输入信息
    ////////////////////////////
    // 高斯点的位置 [N, 2]
    torch::Tensor& gs_pos,
    // 投影到patches中的坐标 [B, N, 2]
    torch::Tensor& gs_in_patches,
    // tiles的水平和垂直分割点 [N]
    torch::Tensor& tiles_x, 
    torch::Tensor& tiles_y,
    // patches 的基本信息
    int p_h,
    int p_w,
    // 高斯点的数量
    int numb_gs,

    ////////////////////////////
    // 输出信息
    ////////////////////////////
    // 每个高斯点触碰到的patch数量
    torch::Tensor& gs_touched_patches,
    // 每个高斯点触碰到的patch数量
    torch::Tensor& gs_in_tiles_x,
    torch::Tensor& gs_in_tiles_y
);

// // 初始化几何空间的缓存容器(前向)
// void init_GPU_memory_fw_CUDA(
//     int numb_pix,    // 当前渲染patch的像素数量
//     int numb_gs,     // 当前渲染高斯球的数量
//     int max_img_h,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
//     int max_img_w,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
//     int patch_numb
// );

// // 初始化几何空间的缓存容器(反向)
// void init_GPU_memory_bw_CUDA(
//     int numb_pix,    // 当前渲染patch的像素数量
//     int numb_gs,     // 当前渲染高斯球的数量
//     int max_img_h,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
//     int max_img_w,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
//     int patch_numb
// );

// // 该函数在初始化存储之后调用
// void clip_GPU_for_workers_CUDA(
//     int input_h,
//     int input_w,
//     int patch_numb 
// );

// // 线程数量等于高斯球数量，计算每个高斯球的影响半径
// torch::Tensor process_gs_for_render_CUDA(
//     int numb_gs,
//     torch::Tensor& gs_conic,
//     float max_img_l
// );

// // 判定每个像素涉及到哪些高斯点
// torch::Tensor gs_index_for_render_CUDA(
//     int pix_numb_single,
//     int pix_numb,
//     int numb_gs,
//     torch::Tensor& pix_xy,
//     torch::Tensor& gs_pos,
//     torch::Tensor& gs_conic,
//     torch::Tensor& gs_ids
// );

// // 前向渲染计算过程
// std::tuple<torch::Tensor, torch::Tensor> 
// render_images_fw_CUDA(
//         int pix_numb_single,
//         int pix_numb,
//         int gs_numb,
//         torch::Tensor& pix_xy,
//         torch::Tensor& gs_pos,
//         torch::Tensor& gs_conic,
//         torch::Tensor& gs_rgb,
//         torch::Tensor& gs_opa,
//         torch::Tensor& bg_rgb
// );

// // 渲染反向传播计算过程
// std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> 
// render_images_bw_CUDA(
//         int pix_numb_single,
//         int pix_numb,
//         int gs_numb,
//         torch::Tensor& pix_xy,
//         torch::Tensor& gs_pos,
//         torch::Tensor& gs_conic,
//         torch::Tensor& gs_rgb,
//         torch::Tensor& gs_opa,
//         torch::Tensor& bg_rgb,
//         torch::Tensor& dL_dI,
//         torch::Tensor& mark_gs_id,
//         torch::Tensor& in_final_T
// );

// // SSIM 前向计算过程
// std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
// fused_ssim_fw_CUDA(
//     float C1,
//     float C2,
//     torch::Tensor &img1,
//     torch::Tensor &img2,
//     bool train
// );

// // SSIM 反向计算过程
// torch::Tensor
// fused_ssim_bw_CUDA(
//     float C1,
//     float C2,
//     torch::Tensor &img1,
//     torch::Tensor &img2,
//     torch::Tensor &dL_dmap,
//     torch::Tensor &dm_dmu1,
//     torch::Tensor &dm_dsigma1_sq,
//     torch::Tensor &dm_dsigma12
// );