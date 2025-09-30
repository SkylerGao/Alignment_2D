// 这个文件是用来包装和调用各个核函数，这里面定义的函数是最终对接Python的函数
#include <torch/torch.h>
#include <torch/extension.h>
#include <cub/cub.cuh>
#include <inttypes.h> 

#include "cuda_config.h"
#include "init_memory.h"
#include "gs_operation.h"
#include "render.h"
// #include "ssim.h"

#include "python_port.h"

// 声明内存存储与转换变量；
ANGS_State angs_state;
// 声明计算规模
dim3 grids;
dim3 blocks;
// 声明约束计算单元，最多支持10个patch
uint32_t s_block[10];
uint32_t e_block[10];
uint32_t s_thread[10];
uint32_t e_thread[10];

// 初始化工作的 grids 和 blocks
void init_GPU_grids_and_blocks_CUDA(
    int max_img_h,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int max_img_w,   // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int patch_numb
)
{
    std::tie(grids, blocks) = Init_GPU_Array_CUDA(max_img_h, max_img_w, patch_numb);
}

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
)
{
    // 各种参数
    int numb_patches = gs_in_patches.size(0);
    int tiles_nx = tiles_x.size(0) - 1;
    int tiles_ny = tiles_y.size(0) - 1;
    // 多线程计算
    Process_GS_Classify <<<(numb_gs + BLOCK_SIZE) / BLOCK_SIZE, BLOCK_SIZE>>>(
        numb_gs,                                                    // 所有高斯点的数量
        numb_patches,                                               // 所有Patch的数量
        p_h, p_w,                                                   // patch的尺寸
        tiles_nx,                                                   // tiles水平方向的数量
        tiles_ny,                                                   // tiles垂直方向的数量
        tiles_x.contiguous().data_ptr<float>(),                     // tiles的水平中心坐标
        tiles_y.contiguous().data_ptr<float>(),                     // tiles的垂直中心坐标
        (float2*)gs_in_patches.contiguous().data_ptr<float>(),      // 所有高斯点在图像坐标系中的位置
        //输出数据
        gs_infos.contiguous().data_ptr<int>()
    );
    cudaDeviceSynchronize();
}

// 该函数在初始化存储之后调用
void clip_GPU_for_workers_CUDA(
    int p_h,
    int p_w,
    int patch_numb 
)
{
    // 全都初始化成0
    for (int i = 0; i < 10; i ++)
    {
        s_block[i] = 0;
        e_block[i] = 0;
        s_thread[i] = 0;
        e_thread[i] = 0;
    }
    // 每一层grid阵列包含的block数量
    int block_in_grid = grids.x * grids.y;
    // 每一层grid阵列包含的thread数量
    int thread_in_grid = block_in_grid * BLOCK_SIZE;
    // 每一个输入图像的像素数量
    int pix_numb_input = p_h * p_w;

    // 计算边界，从第0个开始
    for (int j = 0; j < patch_numb; j ++)
    {
        // 渲染一张图需要的block数量
        int block_numb_used = (pix_numb_input + BLOCK_SIZE - 1) / BLOCK_SIZE;
        // 开始和结束的block索引
        s_block[j] = j * block_in_grid;
        e_block[j] = j * block_in_grid + block_numb_used;
        // 开始和结束的thread索引
        s_thread[j] = j * thread_in_grid;
        e_thread[j] = j * thread_in_grid + pix_numb_input;

        // printf("%u %u %u %u \n", s_block[j], e_block[j], s_thread[j], e_thread[j]);
    }
}


// 初始化几何空间的前向缓存容器
void init_GPU_memory_fw_CUDA(
    int pix_numb_single,  // 当前渲染patch的tiles数量
    int numb_gs,          // 当前渲染高斯球的数量
    int max_img_h,        // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int max_img_w,        // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int patch_numb
)
{
    // 初始化几何存储数据块内存
    angs_state = Init_GPU_Memory_FW_CUDA(numb_gs, pix_numb_single, patch_numb);
    // 初始化渲染grids和blocks
    // std::tie(grids, blocks) = Init_GPU_Array_CUDA(max_img_h, max_img_w, patch_numb);
    // printf("\nFW BLOCK 初始化 %u %u %u \n", blocks.x, blocks.y, blocks.z);
    // printf("\nFW GRIDS 初始化 %u %u %u \n", grids.x, grids.y, grids.z);
}

// 初始化几何空间的反向缓存容器
void init_GPU_memory_bw_CUDA(
    int pix_numb_single,    // 当前渲染patch的像素数量
    int numb_gs,            // 当前渲染高斯球的数量
    int max_img_h,          // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int max_img_w,          // 整张图片渲染的最大尺寸，用来初始化 grids 和 blocks
    int patch_numb
)
{
    // 初始化几何存储数据块内存
    angs_state = Init_GPU_Memory_BW_CUDA(numb_gs, pix_numb_single, patch_numb);
    // 初始化渲染grids和blocks
    // std::tie(grids, blocks) = Init_GPU_Array_CUDA(max_img_h, max_img_w, patch_numb);
    // printf("\nBW BLOCK 初始化 %u %u %u \n", blocks.x, blocks.y, blocks.z);
    // printf("\nBW GRIDS 初始化 %u %u %u \n", grids.x, grids.y, grids.z);
}

// 线程数量等于高斯球数量，计算每个高斯球的影响半径
torch::Tensor process_gs_for_radii_CUDA(
    int numb_gs,
    torch::Tensor& gs_conic,
    float max_img_l
)
{
    // 处理高斯数据：计算每个高斯点半径
    Process_GS_Radii <<<(numb_gs + BLOCK_SIZE) / BLOCK_SIZE, BLOCK_SIZE >>> (
        //输入数据
        numb_gs,                                        // 所有高斯点的数量
        max_img_l,                                      // 图像中较长的一边
        gs_conic.contiguous().data_ptr<float>(),        // 当前高斯椭球的协方差
        //输出数据
        angs_state.gs_conic_inv.data_ptr<float>(),        //当前高斯椭球的逆协方差       
        angs_state.gs_radii.data_ptr<float>()             //当前高斯椭球的影响半径
    );
    
    cudaDeviceSynchronize();

    return angs_state.gs_radii;
}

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
)
{
    int numb_gs = gs_in_tiles.size(0);
    int patch_numb = gs_touched_tiles_numb.size(0);
    int numb_tiles = gs_touched_tiles_numb.size(1);

    // 统计每个tiles中的高斯点ID
    Statistic_GS_in_Tiles <<<(numb_gs + BLOCK_SIZE) / BLOCK_SIZE, BLOCK_SIZE >>> (
        numb_gs,
        patch_numb,
        numb_tiles,
        // 输入数据
        gs_in_tiles.contiguous().data_ptr<int>(),
        // 输出数据
        gs_touched_tiles_numb.contiguous().data_ptr<int>()
    );
    
    cudaDeviceSynchronize();
}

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
)
{   
    int numb_gs = gs_in_tiles.size(0);
    int numb_patch = gs_in_tiles.size(1);
    int numb_tiles = gs_id_in_tile.size(1);
    int max_gs_numb_in_tile = gs_id_in_tile.size(2);
    // 自定义一个计数器
    auto count_tiles = torch::zeros({numb_patch, numb_tiles}, torch::dtype(torch::kInt32).device(gs_in_tiles.device()));
    // 统计每个tiles对应的高斯ID有哪些
    Statistic_ID_in_Tiles <<< (numb_gs + BLOCK_SIZE) / BLOCK_SIZE, BLOCK_SIZE >>> (
        //输入数据
        numb_gs,
        numb_patch,
        numb_tiles,
        max_gs_numb_in_tile,
        gs_in_tiles.contiguous().data_ptr<int>(),
        gs_id.contiguous().data_ptr<int>(),
        count_tiles.contiguous().data_ptr<int>(),
        //输出数据
        gs_id_in_tile.contiguous().data_ptr<int>()
    );

    cudaDeviceSynchronize();
}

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
    
)
{   
    int patch_numb = dist_in_tiles.size(0);
    int tiles_numb = dist_in_tiles.size(1);
    int max_gs_numb_in_tile = dist_in_tiles.size(2);
    // 初始化缓存变量
    torch::Tensor gs_sort_id_buffer = torch::zeros({patch_numb, tiles_numb, max_gs_numb_in_tile},
                                        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    torch::Tensor gs_dist_buffer = torch::zeros({patch_numb, tiles_numb, max_gs_numb_in_tile},
                                        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    // 统计每个tiles对应的高斯ID有哪些
    Generate_Dist_and_ID_in_Tiles <<< patch_numb, tiles_numb >>> (
        //输入数据
        max_gs_numb_in_tile,
        tiles_numb,
        gs_id_in_tiles.contiguous().data_ptr<int>(),        
        (float2*) gs_proj_pos.contiguous().data_ptr<float>(),
        (float2*) tiles_center.contiguous().data_ptr<float>(),
        // 计算用缓存数据
        ids_in_tiles.data_ptr<int>(),
        dist_in_tiles.data_ptr<float>()
    );

    cudaDeviceSynchronize();
 
}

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
)
{
    int patch_numb = dist_in_pix.size(0);
    int pix_numb_single = dist_in_pix.size(1);
    int max_gs_numb_in_pix = dist_in_pix.size(2);
    int tiles_numb = gs_id_in_tiles.size(1);
    
    // 初始化缓存变量
    torch::Tensor gs_sort_id_buffer = torch::zeros({patch_numb, pix_numb_single, max_gs_numb_in_pix},
                                        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    torch::Tensor gs_dist_buffer = torch::zeros({patch_numb, pix_numb_single, max_gs_numb_in_pix},
                                        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    
    // printf("\nFW BLOCK 初始化 %u %u %u \n", blocks.x, blocks.y, blocks.z);
    // printf("\nFW GRIDS 初始化 %u %u %u \n", grids.x, grids.y, grids.z);

    // 统计每个像素对应的高斯ID有哪些
    Generate_Dist_and_ID_in_Pix <<< grids, blocks >>> (
        //输入数据
        max_gs_numb_in_pix,
        pix_numb_single,
        tiles_numb,
        gs_id_in_tiles.contiguous().data_ptr<int>(),
        tiles_grids.contiguous().data_ptr<int>(),
        s_thread,
        e_thread,
        (float2*) gs_proj_pos.contiguous().data_ptr<float>(),
        (float2*) pix_grids.contiguous().data_ptr<float>(),
        // 计算用缓存数据
        ids_in_pix.data_ptr<int>(),
        dist_in_pix.data_ptr<float>()
    );

    cudaDeviceSynchronize();

}

// 对每个像素点扩散对应的高斯ID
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
)
{
    int pix_numb_single = patch_grids.size(1);
    int max_numb = sorted_id_in_tiles.size(2);

    Broadcast_ID_to_All <<< grids, blocks >>> (
        pix_numb_single,
        max_numb,
        tx_numb,
        ty_numb,
        s_thread,
        e_thread,
        tr_x.contiguous().data_ptr<float>(),
        tr_y.contiguous().data_ptr<float>(),
        //输入数据
        (float2*) patch_grids.contiguous().data_ptr<float>(),
        sorted_id_in_tiles.contiguous().data_ptr<int>(),
        // 输出数据
        gs_ids_in_pix.contiguous().data_ptr<int>()
    );
}

// 对每个像素统计渲染需要的ID
void gaussian_cat_id_for_tiles_CUDA(
    // 输入数据
    int numb_pad,
    int tx_numb,
    int ty_numb,
    torch::Tensor& tr_x, 
    torch::Tensor& tr_y,
    // gs_id_in_tiles: [patch, pad_tiles_numb, max_numb]
    torch::Tensor& gs_id_in_tiles,
    // 输出数据
    // cat_id_in_tiles: [cur_patch, tiles_numb, max_numb*(2*pad_numb + 1)**2]
    torch::Tensor& cat_id_in_tiles
)
{
    int patch_numb = gs_id_in_tiles.size(0);

    int max_numb = gs_id_in_tiles.size(2);
    int max_cat_numb = cat_id_in_tiles.size(2);
    
    int tiles_numb = tx_numb * ty_numb;
    int pad_tiles_numb = gs_id_in_tiles.size(1);
    
    // 为每个像素统计高斯点
    Cat_GS_for_Tiles <<< patch_numb, tiles_numb >>> (
            max_numb,
            max_cat_numb,
            tiles_numb,
            pad_tiles_numb,
            tx_numb,
            ty_numb,
            numb_pad,
            gs_id_in_tiles.contiguous().data_ptr<int>(),
            // 输出数据
            cat_id_in_tiles.contiguous().data_ptr<int>()
        );
}

// 前向渲染函数
// # pix_xy: [B, H*W, 2]
// # gs_numb_in_tiles: [B, tiles_numb]
// # sorted_id_in_tiles: [B, tiles_numb, 20]
// # gs_cls: [gs_numb]
// # gs_pos: [B, gs_numb, 2]
// # gs_opa: [gs_numb, 1]
// # gs_rgb: [gs_numb, 3]
// # gs_conic: [gs_numb, 3]
// # bg_rgb: [3]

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
)
{
    int total_gs_numb = gs_pos.size(1);

    // printf("RRRR %u %u %u %u %u %u \n", grids.x, grids.y, grids.z, blocks.x, blocks.y, blocks.z);
    // size_t smem_size = max_gs_in_tile * (sizeof(float3) + sizeof(float3) + sizeof(float2) + sizeof(float));
    // printf("\n Grids %u %u %u \n", grids.x, grids.y, grids.z);
    // printf("\n Blocks %u %u %u \n", blocks.x, blocks.y, blocks.z);
    
    // 每颗像素一个线程
    Render_CUDA_FW <<< grids, blocks>>> (
        /////////////// 输入数据 ///////////////
        pix_numb_single,
        max_gs_in_tile,
        total_gs_numb,
        gs_ids_in_pix.contiguous().data_ptr<int>(),
        (float2*) pix_xy.contiguous().data_ptr<float>(),
        s_thread,
        e_thread,
        gs_conic.contiguous().data_ptr<float>(),
        gs_rgb.contiguous().data_ptr<float>(),
        bg_rgb.contiguous().data_ptr<float>(),
        (float2*) gs_pos.contiguous().data_ptr<float>(),
        gs_opa.contiguous().data_ptr<float>(),
        /////////////// 输出数据 ///////////////
        angs_state.pix_rgb.data_ptr<float>(),
        angs_state.pix_T.data_ptr<float>()
    );

    cudaDeviceSynchronize();

    return {angs_state.pix_rgb, angs_state.pix_T};
}

    
// 渲染反向传播计算过程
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
)
{
    int total_gs_numb = gs_pos.size(1);

    Render_CUDA_BW <<< grids, blocks >>> (
        /////////////// 输入数据 ///////////////
        pix_numb_single,                                            // 像素数量
        total_gs_numb,                                              // 全部高斯点的数量
        max_gs_in_tile,                                             // 每个tiles中高斯点的上限数量
        gs_ids_in_pix.contiguous().data_ptr<int>(),                 // 每个tiles中由近到远排序好的高斯球ID [batch_numb, tiles_numb, max_gs_in_tile]
        (float2*) pix_xy.contiguous().data_ptr<float>(),            // patch当前像素位置 [B, tiles_numb, block_numb (, 2)]
        s_thread,                                                   // 渲染图片的起始 Thread ID
        e_thread,                                                   // 渲染图片的终点 Thread ID
        gs_conic.contiguous().data_ptr<float>(),                    // 高斯球协方差矩阵逆矩阵
        gs_rgb.contiguous().data_ptr<float>(),                      // 高斯椭球的颜色
        bg_rgb.contiguous().data_ptr<float>(),                      // 背景颜色
        (float2*) gs_pos.contiguous().data_ptr<float>(),            // 高斯椭球的中心位置
        gs_opa.contiguous().data_ptr<float>(),                      // 高斯椭球的中心位置
        in_final_T.contiguous().data_ptr<float>(),                  // 前向计算得到的累计透明度
        dL_dI.contiguous().data_ptr<float>(),                       // 背景颜色
        
        /////////////// 输出数据 ///////////////
        angs_state.bd_dL_dgrgb.data_ptr<float>(),
        angs_state.bd_dL_dopa.data_ptr<float>(),
        (float2*) angs_state.bd_dL_dgxy.data_ptr<float>(),
        (float2*) angs_state.bd_dL_dpxy.data_ptr<float>(),
        angs_state.bd_dL_dconic_inv.data_ptr<float>()
    );

    cudaDeviceSynchronize();
  
    return {angs_state.bd_dL_dgrgb, angs_state.bd_dL_dopa, angs_state.bd_dL_dgxy, angs_state.bd_dL_dconic_inv, angs_state.bd_dL_dpxy};
}

// // SSIM 前向计算过程
// std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
// fused_ssim_fw_CUDA(
//     float C1,
//     float C2,
//     torch::Tensor &img1,
//     torch::Tensor &img2,
//     bool train
// )
// {
//     int B  = img1.size(0);
//     int CH = img1.size(1);
//     int H  = img1.size(2);
//     int W  = img1.size(3);

//     // Output SSIM map
//     auto ssim_map = torch::zeros_like(img1, img1.options()).contiguous();

//     // Optionally allocate derivative Tensors
//     auto dm_dmu1       = train ? torch::zeros_like(img1) : torch::empty({0}, img1.options());
//     auto dm_dsigma1_sq = train ? torch::zeros_like(img1) : torch::empty({0}, img1.options());
//     auto dm_dsigma12   = train ? torch::zeros_like(img1) : torch::empty({0}, img1.options());

//     fusedssimCUDA<<<grids, blocks>>>(
//         H, W, CH, C1, C2,
//         img1.contiguous().data_ptr<float>(),
//         img2.contiguous().data_ptr<float>(),
//         ssim_map.data_ptr<float>(),
//         train ? dm_dmu1.data_ptr<float>()       : nullptr,
//         train ? dm_dsigma1_sq.data_ptr<float>() : nullptr,
//         train ? dm_dsigma12.data_ptr<float>()   : nullptr
//     );

//     return std::make_tuple(ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12);
// }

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
// )
// {
//     int B  = img1.size(0);
//     int CH = img1.size(1);
//     int H  = img1.size(2);
//     int W  = img1.size(3);

//     auto dL_dimg1 = torch::zeros_like(img1);

//     fusedssim_backwardCUDA<<<grids, blocks>>>(
//         H, W, CH, C1, C2,
//         img1.contiguous().data_ptr<float>(),
//         img2.contiguous().data_ptr<float>(),
//         dL_dmap.contiguous().data_ptr<float>(),
//         dL_dimg1.data_ptr<float>(),
//         dm_dmu1.contiguous().data_ptr<float>(),
//         dm_dsigma1_sq.contiguous().data_ptr<float>(),
//         dm_dsigma12.contiguous().data_ptr<float>()
//     );

//     return dL_dimg1;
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