#pragma once
#include <stdio.h>
#include <iostream>

// 初始化工作的 grids 和 blocks
void init_GPU_grids_and_blocks_CUDA(
    int max_img_h,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int max_img_w,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int patch_numb
);

// 输入初始高斯点位置和图片的锚点位置
// 计算anchors并进行分类
void gaussian_classification_CUDA(
    ////////////////////////////
    // 输入信息
    ////////////////////////////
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
    torch::Tensor& gs_infos
);

// 该函数在初始化存储之后调用
void clip_GPU_for_workers_CUDA(
    int input_h,
    int input_w,
    int patch_numb 
);

// 初始化几何空间的缓存容器(前向)
void init_GPU_memory_fw_CUDA(
    int tiles_numb,  // 当前渲染patch的tiles数量
    int numb_gs,     // 当前渲染高斯球的数量
    int max_img_h,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int max_img_w,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int patch_numb
);

// 初始化几何空间的缓存容器(反向)
void init_GPU_memory_bw_CUDA(
    int numb_pix,    // 当前渲染patch的像素数量
    int numb_gs,     // 当前渲染高斯球的数量
    int max_img_h,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int max_img_w,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int patch_numb
);

// 线程数量等于高斯球数量，计算每个高斯球的影响半径
torch::Tensor process_gs_for_radii_CUDA(
    int numb_gs,
    torch::Tensor& gs_conic,
    float max_img_l
);

// 统计每个patch的每个tiles有多少个高斯点
void gaussian_statistic_numb_for_tiles_CUDA(
    ////////////////////////////
    // 输入信息
    ////////////////////////////
    // gs_in_tiles: [gs_numb, patch_numb]
    torch::Tensor& gs_in_tiles,
    ////////////////////////////
    // 输出信息
    ////////////////////////////
    // 每个高斯点触碰到的patch数量
    // tile_numb: [patch_numb, tile_numb_x*tile_numb_y]
    torch::Tensor& gs_touched_tiles_numb
);

// 统计每个patch中每个tiles对应的高斯点ID
void gaussian_statistic_id_for_tiles_CUDA(
    ////////////////////////////
    // 输入信息
    ////////////////////////////
    // gs_in_patches: [gs_numb, patch_numb]
    torch::Tensor& gs_in_tiles,
    // gs_id: [gs_numb]
    torch::Tensor& gs_id,
    ////////////////////////////
    // 输出信息
    ////////////////////////////
    // 每个tile存储的高斯ID有哪些
    // gs_id_in_tile: [patch_numb, tile_numb_y*tile_numb_x, max_pts_numb]
    torch::Tensor& gs_id_in_tile
);

// 对每个patch中每个tiles对应的高斯点ID进行排序
void gaussian_statistic_dist_and_ids_for_tiles_CUDA(
    ////////////////////////////
    // 输入信息
    ////////////////////////////
    // gs_in_patches: [patch, tiles_numb, max_numb]
    torch::Tensor& gs_id_in_tiles,
    // gs_proj_pos: [gs_numb]
    torch::Tensor& gs_proj_pos,
    // tiles_center: [gs_numb]
    torch::Tensor& tiles_center,
    ////////////////////////////
    // 输出信息
    ////////////////////////////
    // 排序完毕后的ID顺序
    // ids_in_tiles: [patch_numb, tile_numb_y*tile_numb_x, max_numb]
    torch::Tensor& ids_in_tiles,
    // dist_in_tiles: [patch_numb, tile_numb_y*tile_numb_x, max_numb]
    torch::Tensor& dist_in_tiles
    
);

// 对每个patch中每个pixels对应的高斯点ID进行排序
void gaussian_statistic_dist_and_ids_for_pixels_CUDA(
    ////////////////////////////
    // 输入信息
    ////////////////////////////
    // gs_in_patches: [patch, tiles_numb, max_numb]
    torch::Tensor& gs_id_in_tiles,
    // gs_proj_pos: [gs_numb]
    torch::Tensor& gs_proj_pos,
    // pix_grids: [patch, p_h*p_w, 2]
    torch::Tensor& pix_grids,
    // tiles_grids: [patch, p_h*p_w]
    torch::Tensor& tiles_grids,
    ////////////////////////////
    // 输出信息
    ////////////////////////////
    // 排序完毕后的ID顺序
    // ids_in_pix: [patch_numb, p_h*p_w, max_numb]
    torch::Tensor& ids_in_pix,
    // dist_in_pix: [patch_numb, p_h*p_w, max_numb]
    torch::Tensor& dist_in_pix
);

// 前向渲染计算过程
std::tuple<torch::Tensor, torch::Tensor> 
render_images_fw_CUDA(
        int pix_numb_single,
        int max_gs_in_tile,
        torch::Tensor& gs_ids_in_pix,
        torch::Tensor& pix_xy,
        torch::Tensor& gs_pos,
        torch::Tensor& gs_conic,
        torch::Tensor& gs_rgb,
        torch::Tensor& gs_opa,
        torch::Tensor& bg_rgb
);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> 
render_images_bw_CUDA(
        int pix_numb_single,
        int max_gs_in_tile,
        torch::Tensor& gs_ids_in_pix,
        torch::Tensor& pix_xy,
        torch::Tensor& gs_pos,
        torch::Tensor& gs_conic,
        torch::Tensor& gs_rgb,
        torch::Tensor& gs_opa,
        torch::Tensor& bg_rgb,
        torch::Tensor& dL_dI,
        torch::Tensor& in_final_T
);

void broadcast_id_to_pixels_CUDA(
    ////////////////////////////
    // 输入信息
    ////////////////////////////
    // 分度标尺
    int tx_numb,
    int ty_numb,
    torch::Tensor& tr_x, 
    torch::Tensor& tr_y,
    // patch_grids: [patch, pix_numb, 2]
    torch::Tensor& patch_grids,
    // 排序完毕后的ID顺序
    // ids_in_tiles: [patch_numb, tile_numb_y*tile_numb_x, max_numb]
    torch::Tensor& sorted_id_in_tiles,
    ////////////////////////////
    // 输出信息
    ////////////////////////////
    // gs_ids_in_pix: [cur_patch, self.p_h*self.p_w, max_numb]
    torch::Tensor& gs_ids_in_pix
);

// 对每个像素统计渲染需要的ID
void gaussian_cat_id_for_tiles_CUDA(
    // 输入数据
    int numb_pad,
    int tx_numb,
    int ty_numb,
    torch::Tensor& tr_x, 
    torch::Tensor& tr_y,
    // gs_id_in_tiles: [patch, tiles_numb, max_numb]
    torch::Tensor& gs_id_in_tiles,
    // 输出数据
    // gs_ids_in_pix: [cur_patch, self.p_h*self.p_w, max_numb]
    torch::Tensor& cat_id_in_tiles
);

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