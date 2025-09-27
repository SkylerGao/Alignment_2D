#include <torch/torch.h>
#include <cub/cub.cuh>
#include <pybind11/pybind11.h>
#include <cooperative_groups.h>
#include <cmath>

namespace cg = cooperative_groups;
namespace py = pybind11;

#include "cuda_config.h"
#include "init_memory.h"


// 初始化计算需要的显存数据
ANGS_State Init_GPU_Memory_FW_CUDA(int numb_gs, int pix_numb_single, int numb_patch)
{
    // 初始化
    ANGS_State state;
    // 定义不同的数据类型
    auto float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    // 初始化赋值
    state.gs_conic_inv = torch::zeros({numb_gs, 3}, float_opts);
    state.gs_radii     = torch::zeros({numb_gs, 1}, float_opts);
    state.pix_rgb      = torch::zeros({numb_patch, pix_numb_single, 3}, float_opts);
    state.pix_T        = torch::zeros({numb_patch, pix_numb_single, 1}, float_opts);
    
    return state;
};

// 初始化计算需要的显存数据
ANGS_State Init_GPU_Memory_BW_CUDA(int numb_gs, int pix_numb_single, int numb_patch)
{
    // 初始化
    ANGS_State state;
    // 定义不同的数据类型
    auto float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    // 初始化赋值
    state.bd_dL_dconic_inv = torch::zeros({numb_gs, 3}, float_opts);
    state.bd_dL_dgrgb      = torch::zeros({numb_gs, 3}, float_opts);
    state.bd_dL_dgxy       = torch::zeros({numb_patch, numb_gs, 2}, float_opts);
    state.bd_dL_dopa       = torch::zeros({numb_gs, 1}, float_opts);
    state.bd_dL_dpxy       = torch::zeros({numb_patch, pix_numb_single, 2}, float_opts);

    return state;
};

// 初始化图片计算阵列的数据
std::tuple<dim3, dim3> Init_GPU_Array_CUDA(
    const int img_h, 
    const int img_w, 
    const int img_numb
)
{
    dim3 grids((img_w + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X, (img_h + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y, img_numb);
    dim3 blocks(BLOCK_SIZE_X, BLOCK_SIZE_Y, 1);

    return std::make_tuple(grids, blocks);
};