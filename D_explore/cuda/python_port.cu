// 这个文件是用来包装和调用各个核函数，这里面定义的函数是最终对接Python的函数
#include <torch/torch.h>
#include <torch/extension.h>
#include <cub/cub.cuh>
#include <inttypes.h> 

#include "cuda_config.h"
// #include "init_memory.h"
#include "gs_operation.h"

#include "python_port.h"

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
)
{
    // 各种参数
    int numb_patches = gs_in_patches.size(0);
    int tiles_nx = tiles_x.size(0);
    int tiles_ny = tiles_y.size(0);
    // 多线程计算
    Process_GS_Classify <<<(numb_gs + BLOCK_SIZE) / BLOCK_SIZE, BLOCK_SIZE>>>(
        numb_gs,                                                    // 所有高斯点的数量
        numb_patches,                                               // 所有Patch的数量
        tiles_nx,                                                   // tiles水平方向的数量
        tiles_ny,                                                   // tiles垂直方向的数量
        tiles_x.contiguous().data_ptr<float>(),                     // tiles的水平中心坐标
        tiles_y.contiguous().data_ptr<float>(),                     // tiles的垂直中心坐标
        (float2*)gs_in_patches.contiguous().data_ptr<float>(),      // 所有高斯点在图像坐标系中的位置
        //输出数据
        gs_touched_patches.contiguous().data_ptr<bool>(),
        gs_in_tiles_x.contiguous().data_ptr<float>(),
        gs_in_tiles_y.contiguous().data_ptr<float>()
    );
    cudaDeviceSynchronize();
}

// // 声明内存存储与转换变量；
// GS_State gs_state;
// // 声明计算规模
// dim3 grids;
// dim3 blocks;
// // 声明约束计算单元，最多支持10个patch
// uint32_t s_block[10];
// uint32_t e_block[10];
// uint32_t s_thread[10];
// uint32_t e_thread[10];

// // 初始化几何空间的前向缓存容器
// void init_GPU_memory_fw_CUDA(
//     int numb_pix,    // 当前渲染patch的像素数量
//     int numb_gs,     // 当前渲染高斯球的数量
//     int max_img_h,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
//     int max_img_w,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
//     int patch_numb
// )
// {
//     // 初始化几何存储数据块内存
//     gs_state = Init_GPU_Memory_FW_CUDA(numb_gs, numb_pix, GS_BUFFER, patch_numb);
//     // 初始化渲染grids和blocks
//     std::tie(grids, blocks) = Init_GPU_Array_CUDA(max_img_h, max_img_w, patch_numb);
//     // printf("\nFW BLOCK 初始化 %u %u %u \n", blocks.x, blocks.y, blocks.z);
//     // printf("\nFW GRIDS 初始化 %u %u %u \n", grids.x, grids.y, grids.z);
// }

// // 初始化几何空间的反向缓存容器
// void init_GPU_memory_bw_CUDA(
//     int numb_pix,    // 当前渲染patch的像素数量
//     int numb_gs,     // 当前渲染高斯球的数量
//     int max_img_h,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
//     int max_img_w,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
//     int patch_numb
// )
// {
//     // 初始化几何存储数据块内存
//     gs_state = Init_GPU_Memory_BW_CUDA(numb_gs, numb_pix, patch_numb);
//     // 初始化渲染grids和blocks
//     std::tie(grids, blocks) = Init_GPU_Array_CUDA(max_img_h, max_img_w, patch_numb);
//     // printf("\nBW BLOCK 初始化 %u %u %u \n", blocks.x, blocks.y, blocks.z);
//     // printf("\nBW GRIDS 初始化 %u %u %u \n", grids.x, grids.y, grids.z);
// }

// // 该函数在初始化存储之后调用
// void clip_GPU_for_workers_CUDA(
//     int input_h,
//     int input_w,
//     int patch_numb 
// )
// {
//     // 全都初始化成0
//     for (int i = 0; i < 10; i ++)
//     {
//         s_block[i] = 0;
//         e_block[i] = 0;
//         s_thread[i] = 0;
//         e_thread[i] = 0;
//     }
//     // 每一层grid阵列包含的block数量
//     int block_in_grid = grids.x * grids.y;
//     // printf("\nCLIP BLOCK 初始化 %u %u %u \n", blocks.x, blocks.y, blocks.z);
//     // printf("\nCLIP GRIDS 初始化 %u %u %u \n", grids.x, grids.y, grids.z);

//     // 每一层grid阵列包含的thread数量
//     int thread_in_grid = block_in_grid * BLOCK_SIZE;
//     // 每一个输入图像的像素数量
//     int pix_numb_input = input_h * input_w;
//     // 计算边界，从第0个开始
//     for (int j = 0; j < patch_numb; j ++)
//     {
//         // 渲染一张图需要的block数量
//         int block_numb_used = (pix_numb_input + BLOCK_SIZE - 1) / BLOCK_SIZE;
//         // 开始和结束的block索引
//         s_block[j] = j * block_in_grid;
//         e_block[j] = j * block_in_grid + block_numb_used;
//         // 开始和结束的thread索引
//         s_thread[j] = j * thread_in_grid;
//         e_thread[j] = j * thread_in_grid + pix_numb_input;
//         // printf("线程约束 %u %u\n", s_thread[j], e_thread[j]);
//         // printf("块约束   %u %u\n", s_block[j], e_block[j]);
//     }
// }

// // 线程数量等于高斯球数量，计算每个高斯球的影响半径
// torch::Tensor process_gs_for_render_CUDA(
//     int numb_gs,
//     torch::Tensor& gs_conic,
//     float max_img_l
// )
// {
//     // 处理高斯数据：计算每个高斯点半径
//     Process_GS_Radii <<<(numb_gs + BLOCK_SIZE) / BLOCK_SIZE, BLOCK_SIZE >>> (
//         //输入数据
//         numb_gs,                                        // 所有高斯点的数量
//         max_img_l,                                      // 图像中较长的一边
//         gs_conic.contiguous().data_ptr<float>(),        // 当前高斯椭球的协方差
//         //输出数据
//         gs_state.gs_conic_inv.data_ptr<float>(),        //当前高斯椭球的逆协方差       
//         gs_state.gs_radii.data_ptr<float>()             //当前高斯椭球的影响半径
//     );
    
//     return gs_state.gs_radii;
// }

// // 线程数量等于像素数量，计算每个像素影响哪些高斯球
// // 每个像素有一个长度为 max_gs 数量的列表，存储了最多 max_gs 个影响当前像素渲染的高斯椭球
// torch::Tensor gs_index_for_render_CUDA(
//     int pix_numb_single,
//     int pix_numb,
//     int gs_numb,
//     torch::Tensor& pix_xy,
//     torch::Tensor& gs_pos,
//     torch::Tensor& gs_conic,
//     torch::Tensor& gs_ids
// )
// {   
//     // 展平tensor
//     torch::Tensor pix_xy_flat = pix_xy.reshape({pix_numb, 2});
//     // printf("GRIDS 初始化 %u %u %u\n", grids.x, grids.y, grids.z);
//     // printf("BLOCK 初始化 %u %u %u\n", blocks.x, blocks.y, blocks.z);
    
//     // 处理高斯数据：计算每个高斯点的ID和半径
//     Get_GS_ID_for_Render_CUDA <<< grids, blocks >>> (
//         // 输入数据
//         pix_numb_single,
//         gs_numb,
//         s_block,
//         e_block,
//         s_thread,
//         e_thread,
//         (int*) gs_ids.contiguous().data_ptr<int>(),             // 所有高斯点的索引ID
//         (float2*) gs_pos.contiguous().data_ptr<float>(),        // 所有2D高斯椭球的中心位置
//         (float2*) pix_xy_flat.contiguous().data_ptr<float>(),   // patches 里面当前的像素坐标
//         gs_state.gs_radii.data_ptr<float>(),                    // 2D高斯椭球的影响半径
//         // 输出数据
//         gs_state.pix_gs_ids.data_ptr<int>()                     // 每个高斯点渲染时候需要使用的高斯球ID索引
//     );

//     cudaDeviceSynchronize();

//     return gs_state.pix_gs_ids;
// }
        
// // 前向渲染函数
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
// )
// {
//     // 展平tensor
//     torch::Tensor pix_xy_flat = pix_xy.reshape({pix_numb, 2});
    
//     // 每颗像素一个线程
//     Render_CUDA_FW <<< grids, blocks >>> (
//         /////////////// 输入数据 ///////////////
//         pix_numb_single,                                               // 单张图片的像素数量
//         gs_numb,                                                // 所有高斯点的数量
//         gs_state.pix_gs_ids.data_ptr<int>(),                    // 每个像素点对应的高斯ID
//         (float2*) pix_xy_flat.contiguous().data_ptr<float>(),   // patch 像素
//         s_block,
//         e_block,
//         s_thread,
//         e_thread,
//         gs_conic.contiguous().data_ptr<float>(),                // 高斯球协方差矩阵逆矩阵
//         gs_rgb.contiguous().data_ptr<float>(),                  // 高斯椭球的颜色
//         bg_rgb.contiguous().data_ptr<float>(),                  // 背景颜色
//         (float2*) gs_pos.contiguous().data_ptr<float>(),        // 高斯椭球的中心位置
//         gs_opa.contiguous().data_ptr<float>(),                  // 高斯椭球的中心位置
//         /////////////// 输出数据 ///////////////
//         gs_state.pix_rgb.data_ptr<float>(),
//         gs_state.pix_T.data_ptr<float>()
//     );

//     cudaDeviceSynchronize();

//     return {gs_state.pix_rgb, gs_state.pix_T};
// }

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
// )
// {
//     // 展平tensor
//     torch::Tensor pix_xy_flat = pix_xy.reshape({pix_numb, 2});

//     Render_CUDA_BW <<< grids, blocks >>> (
//         /////////////// 输入数据 ///////////////
//         pix_numb_single,                                            // 像素数量
//         gs_numb,                                                    // 所有高斯点的数量
//         (int*) mark_gs_id.data_ptr<int>(),                          // 每个像素点对应的高斯ID
//         (float2*) pix_xy_flat.contiguous().data_ptr<float>(),       // patch 像素
//         s_block,                                                    // 渲染图片的起始 Block ID
//         e_block,                                                    // 渲染图片的终点 Block ID
//         s_thread,                                                   // 渲染图片的起始 Thread ID
//         e_thread,                                                   // 渲染图片的终点 Thread ID
//         gs_conic.contiguous().data_ptr<float>(),                    // 高斯球协方差矩阵逆矩阵
//         gs_rgb.contiguous().data_ptr<float>(),                      // 高斯椭球的颜色
//         bg_rgb.contiguous().data_ptr<float>(),                      // 背景颜色
//         (float2*) gs_pos.contiguous().data_ptr<float>(),            // 高斯椭球的中心位置
//         gs_opa.contiguous().data_ptr<float>(),                      // 高斯椭球的中心位置
//         in_final_T.contiguous().data_ptr<float>(),                  // 前向计算得到的累计透明度
//         dL_dI.contiguous().data_ptr<float>(),                       // 背景颜色
        
//         /////////////// 输出数据 ///////////////
//         gs_state.bd_dL_dgrgb.data_ptr<float>(),
//         gs_state.bd_dL_dopa.data_ptr<float>(),
//         (float2*) gs_state.bd_dL_dgxy.data_ptr<float>(),
//         (float2*) gs_state.bd_dL_dpxy.data_ptr<float>(),
//         gs_state.bd_dL_dconic_inv.data_ptr<float>()
//     );

//     cudaDeviceSynchronize();
  
//     return {gs_state.bd_dL_dgrgb, gs_state.bd_dL_dopa, gs_state.bd_dL_dgxy, gs_state.bd_dL_dconic_inv, gs_state.bd_dL_dpxy};
// }

