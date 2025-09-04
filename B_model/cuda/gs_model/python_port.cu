// 这个文件是用来包装和调用各个核函数，这里面定义的函数是最终对接Python的函数
#include <torch/torch.h>
#include <torch/extension.h>
#include <cub/cub.cuh>
#include <inttypes.h> 

#include "cuda_config.h"
#include "init_memory.h"
#include "gs_operation.h"
#include "render.h"
#include "python_port.h"

// 声明智能指针，没有指向任何对象；
std::shared_ptr<GS_State> gs_state;
// 声明智能指针
dim3 grids;
dim3 blocks;

// 初始化几何空间的前向缓存容器
void init_GPU_memory_CUDA(
    torch::Tensor& pix_xy,
    torch::Tensor& gs_pos,
    int img_h,
    int img_w,
    int patch_numb)
{
    // 初始化使用的显存模块
    // CUDA数据包内容格式 
    uint32_t numb_gs = gs_pos.size(0);
    uint32_t numb_pix = pix_xy.size(0)*pix_xy.size(1);

    gs_state = std::make_shared<GS_State>();
    // 初始化几何存储数据块内存
    Init_GPU_Memory_CUDA(numb_gs, numb_pix, GS_BUFFER, *gs_state);
    
    // 初始化渲染grids和blocks
    Init_GPU_Array_CUDA(img_h, img_w, patch_numb, grids, blocks);
    // printf("AAAAA  %u %u %u \n", grids.x, grids.y, grids.z);
}

// 线程数量等于高斯球数量，计算每个高斯球的影响半径
torch::Tensor process_gs_for_render_CUDA(
    torch::Tensor& gs_pos,
    torch::Tensor& gs_conic,
    float max_img_l
)
{
    uint32_t numb_gs = gs_pos.size(0);
    // 处理高斯数据：计算每个高斯点半径
    Process_GS <<<(numb_gs + BLOCK_SIZE) / BLOCK_SIZE, BLOCK_SIZE >>> (
        //输入数据
        numb_gs,                                                 // 所有高斯点的数量
        max_img_l,                                               // 图像中较长的一边
        (float3*) gs_conic.contiguous().data_ptr<float>(),       // 当前高斯椭球的协方差
        //输出数据
        gs_state->gs_conic_inv, //当前高斯椭球的逆协方差       
        gs_state->gs_radii      //当前高斯椭球的影响半径
    );

    torch::Tensor gs_radii = torch::from_blob(
        gs_state->gs_radii, 
        {numb_gs, 1}, 
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)
    ).clone();
    
    return gs_radii;
}

// 线程数量等于高斯球数量，计算每个像素影响哪些高斯球
// 每个像素有一个长度为 max_gs 数量的列表，存储了最多 max_gs 个影响当前像素渲染的高斯椭球
torch::Tensor gs_index_for_render_CUDA(
    torch::Tensor& pix_xy,
    torch::Tensor& gs_pos,
    torch::Tensor& gs_conic,
    torch::Tensor& gs_ids
)
{
    uint32_t batch_pix_numb = pix_xy.size(0)*pix_xy.size(1);
    // 展平tensor
    torch::Tensor pix_xy_flat = pix_xy.reshape({batch_pix_numb, 2});
    uint32_t numb_gs = gs_pos.size(0);
    
    // 处理高斯数据：计算每个高斯点的ID和半径
    Get_GS_ID_for_Render_CUDA <<< grids, blocks >>> (
        // 输入数据
        batch_pix_numb,      // 输入点云的数量
        numb_gs,            // 所有高斯点的数量
        (uint32_t*) gs_ids.contiguous().data_ptr<int>(),        // 所有高斯点的索引ID
        (float2*) gs_pos.contiguous().data_ptr<float>(),        // 所有2D高斯椭球的中心位置
        (float2*) pix_xy_flat.contiguous().data_ptr<float>(),   // patches 里面当前的像素坐标
        gs_state->gs_radii,                                     // 2D高斯椭球的影响半径
        // 输出数据
        gs_state->pix_gs_ids                                    // 每个高斯点渲染时候需要使用的高斯球ID索引
    );

    cudaDeviceSynchronize();

    torch::Tensor pix_gs_ids = torch::from_blob(
        gs_state->pix_gs_ids, 
        {GS_BUFFER * batch_pix_numb}, 
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA)
    ).clone();
    
    return pix_gs_ids;
}

// 前向渲染函数
std::tuple<torch::Tensor, torch::Tensor> 
render_images_FW_CUDA(
        torch::Tensor& pix_xy,
        torch::Tensor& gs_pos,
        torch::Tensor& gs_conic,
        torch::Tensor& gs_rgb,
        torch::Tensor& gs_opa,
        torch::Tensor& bg_rgb
)
{
    uint32_t batch_pix_numb = pix_xy.size(0)*pix_xy.size(1);
    uint32_t numb_gs = gs_pos.size(0);

    // 每颗像素一个线程
    Render_CUDA_FW <<< grids, blocks >>> (
        /////////////// 输入数据 ///////////////
        batch_pix_numb,                                     // 像素数量
        numb_gs,                                            // 所有高斯点的数量
        (float2*) pix_xy.contiguous().data_ptr<float>(),    // patch 像素
        gs_state->pix_gs_ids,                               // 每个像素点对应的高斯ID
        (float3*) gs_conic.contiguous().data_ptr<float>(),  // 高斯球协方差矩阵逆矩阵
        (float3*) gs_rgb.contiguous().data_ptr<float>(),    // 高斯椭球的颜色
        (float3*) bg_rgb.contiguous().data_ptr<float>(),    // 背景颜色
        (float2*) gs_pos.contiguous().data_ptr<float>(),    // 高斯椭球的中心位置
        gs_opa.contiguous().data_ptr<float>(),              // 高斯椭球的中心位置
        /////////////// 输出数据 ///////////////
        gs_state->pix_rgb,
        gs_state->fd_final_T
    );

    cudaDeviceSynchronize();

    torch::Tensor pix_rgbs = torch::from_blob(
        gs_state->pix_rgb, 
        {batch_pix_numb, 3}, 
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)
    ).clone();

    torch::Tensor final_T = torch::from_blob(
        gs_state->fd_final_T, 
        {batch_pix_numb}, 
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)
    ).clone();
    
    return {pix_rgbs, final_T};
}

// 渲染反向传播计算过程
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> 
render_images_BW_CUDA(
        torch::Tensor& pix_xy,
        torch::Tensor& gs_pos,
        torch::Tensor& gs_conic,
        torch::Tensor& gs_rgb,
        torch::Tensor& gs_opa,
        torch::Tensor& bg_rgb,
        torch::Tensor& dL_dI,
        torch::Tensor& mark_gs_id,
        torch::Tensor& in_final_T
)
{
    uint32_t batch_pix_numb = pix_xy.size(0)*pix_xy.size(1);
    uint32_t numb_gs = gs_pos.size(0);
    
    Render_CUDA_BW <<< grids, blocks >>> (
        /////////////// 输入数据 ///////////////
        batch_pix_numb,                                     // 像素数量
        numb_gs,                                            // 所有高斯点的数量
        (float2*) pix_xy.contiguous().data_ptr<float>(),    // patch 像素
        (uint32_t*) mark_gs_id.contiguous().data_ptr<int>(),       // 每个像素点对应的高斯ID
        (float3*) gs_conic.contiguous().data_ptr<float>(),  // 高斯球协方差矩阵逆矩阵
        (float3*) gs_rgb.contiguous().data_ptr<float>(),    // 高斯椭球的颜色
        (float3*) bg_rgb.contiguous().data_ptr<float>(),    // 背景颜色
        (float2*) gs_pos.contiguous().data_ptr<float>(),    // 高斯椭球的中心位置
        gs_opa.contiguous().data_ptr<float>(),              // 高斯椭球的中心位置
        in_final_T.contiguous().data_ptr<float>(),          // 前向计算得到的累计透明度
        (float3*) dL_dI.contiguous().data_ptr<float>(),     // 背景颜色
        
        /////////////// 输出数据 ///////////////
        gs_state->bd_dL_dgrgb,
        gs_state->bd_dL_dopa,
        gs_state->bd_dL_dgxy,
        gs_state->bd_dL_dpxy,
        gs_state->bd_dL_dconic_inv
    );
    
    cudaDeviceSynchronize();
    
    torch::Tensor dL_dgrgb = torch::from_blob(
        gs_state->bd_dL_dgrgb, 
        {numb_gs, 3}, 
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)
    ).clone();

    torch::Tensor dL_dopa = torch::from_blob(
        gs_state->bd_dL_dopa, 
        {numb_gs, 1}, 
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)
    ).clone();

    torch::Tensor dL_dgxy = torch::from_blob(
        gs_state->bd_dL_dgxy, 
        {numb_gs, 2}, 
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)
    ).clone();

    torch::Tensor dL_dconic_inv = torch::from_blob(
        gs_state->bd_dL_dconic_inv, 
        {numb_gs, 3}, 
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)
    ).clone();
    
    torch::Tensor dL_dpxy = torch::from_blob(
        gs_state->bd_dL_dpxy, 
        {batch_pix_numb, 2}, 
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)
    ).clone();

    return {dL_dgrgb, dL_dopa, dL_dgxy, dL_dconic_inv, dL_dpxy};
}
