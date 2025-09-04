#include <torch/torch.h>
#include <cub/cub.cuh>
#include <pybind11/pybind11.h>
#include <cooperative_groups.h>
#include <cmath>

namespace cg = cooperative_groups;
namespace py = pybind11;

#include "cuda_config.h"
#include "init_memory.h"

// C++ 中的高级定义法 定义一个函数 resizeFunctional，它接收一个 tensor t，返回一个“函数”。
// 这个函数接收参数 N，把 t resize 成长度为 N，并返回 t 的原始数据地址（以 char* 形式）。
std::function<char*(size_t N)> resizeFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N)
    {
        t.resize_({(long long)N});
		return reinterpret_cast<char*>(t.contiguous().data_ptr());
    };
    return lambda;
}

template <typename T>
static void obtain(char*& chunk, T*& ptr, std::size_t count, std::size_t alignment, const char* name)
{   
    std::size_t offset = (reinterpret_cast<std::size_t>(chunk) + alignment - 1) & ~(alignment - 1);
    
    // 将对齐后的地址给指针T*，让他指向新的内存区域；
    ptr = reinterpret_cast<T*>(offset);
    
    // 分配count个T类型的元素大小的内存；
    // 在C++中，指针的加法会自动考虑元素类型的大小(sizeof(T))；
    chunk = reinterpret_cast<char*>(ptr + count);
    
    // // --------- 打印申请内存信息 ---------
    // uintptr_t start_addr = reinterpret_cast<uintptr_t>(ptr);
    // uintptr_t end_addr   = reinterpret_cast<uintptr_t>(chunk);
    // std::size_t bytes    = end_addr - start_addr;
    // std::size_t elems    = bytes / sizeof(T);

    // printf("\n[obtain] name = %s, ptr = %p, chunk (next) = %p, bytes = %zu, elements = %zu, sizeof(T) = %zu\n",
    //        name, (void*)start_addr, (void*)end_addr, bytes, elems, sizeof(T));
}

// 计算所需内存大小，P表示需要分配的元素个数；
template<typename T>
size_t required(size_t numb_gs, size_t numb_pix, size_t numb_gs_max)
{   
    char* size = nullptr;
    // 通过调用 T::fromChunk(size, P) 来计算所需内存大小；这个过程没有分配任何内存，单纯计算需要的显存；
    T::fromChunk(size, numb_gs, numb_pix, numb_gs_max);
    // 加128字节是为了保证内存安全和对齐，避免边界问题和提升性能，是内存分配中的一种常见“保险”做法。
    return ((size_t)size) + 128;
}

GS_State GS_State::fromChunk(char*& chunk, size_t numb_gs, size_t numb_pix, size_t numb_gs_max)
{
    GS_State gaussian;
    // 高斯椭球数据 
    obtain(chunk, gaussian.gs_conic_inv, numb_gs, 128, "gs_conic_inv");             // float3* 2D协方差逆矩阵分配内存
    obtain(chunk, gaussian.gs_radii, numb_gs, 128,"gs_radii");                      // float* 每个高斯椭球在2D空间的影响半径，数量与高斯数量相同
    obtain(chunk, gaussian.bd_dL_dconic_inv, 3*numb_gs, 128, "bd_dL_dconic_inv");   // float3* gs_conic 反传数据
    obtain(chunk, gaussian.bd_dL_dgrgb, 3*numb_gs, 128, "bd_dL_dgrgb");             // float3* 高斯球颜色 反传数据
    obtain(chunk, gaussian.bd_dL_dgxy, 2*numb_gs, 128, "bd_dL_dgxy");               // float2* 高斯球位置 反传数据
    obtain(chunk, gaussian.bd_dL_dopa, numb_gs, 128, "bd_dL_dopa");                 // float*  高斯球透明度 反传数据

    // 像素数据
    obtain(chunk, gaussian.pix_rgb, numb_pix, 128, "pix_rgb");                      // float3* 像素颜色
    obtain(chunk, gaussian.fd_final_T, numb_pix, 128, "fd_final_T");                  // float* 像素透明度
    obtain(chunk, gaussian.bd_dL_dpxy, numb_pix, 128, "bd_dL_dpxy");                  // float* 像素位置数据
    // 缓存数据
    obtain(chunk, gaussian.pix_gs_ids, numb_gs_max*numb_pix, 128, "pix_gs_ids");      // uint32_t* 每个像素渲染的时候需要使用的高斯球ID；

    // 最总返回结构体
    return gaussian;
}

// 初始化计算需要的显存数据
void Init_GPU_Memory_CUDA(uint32_t numb_gs, uint32_t numb_pix, uint32_t numb_gs_max, GS_State& gs_State)
{
    // 定义基础的张量配置，C++中定义张量需要指定基础配置，包括数据类型，设备信息等，torch::TensorOptions 就是包含这些信息的结构体；
    auto byte_opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA);
    // 创建一个空的几何缓冲区，用于存储每个 Gaussian 的投影几何属性
    // 稍后会在 CUDA 代码中根据具体需要进行重新分配，所以这里尺寸 {0} 不重要
    torch::Tensor gs_buffer = torch::empty({0}, byte_opts);
    // size_t 是 无符号整数的定义，等价于 unsigned long 类型，常表示8字节
    // 相当于定义了一个函数接口，gs_func 可以传入 size_t 格式的数据，比如有P个高斯点，size_t = P
    std::function<char* (size_t)> gs_func = resizeFunctional(gs_buffer);
    // 建立一个 GS_State 对象，究竟需要多少显存；
    // 注意，这里只是说 "每个点建立", 实际上最后只有一个结构体，这一个结构体里包含了numb_points个点；
    size_t gs_chunk_size = required<GS_State>(numb_gs, numb_pix, numb_gs_max);
    // 定义一个指针，指向这块分配的显存；
    // gs_buffer 是一个分配内存的函数，见torch_port中的定义；
    // 经过这个函数，申请内存的操作已经完成，可以将这块内存用作 GS_State 结构体的初始化了；
    char* gs_chunkptr = gs_func(gs_chunk_size);
    // 所有内存初始化，这样代码中随意return也不会有脏数据
    cudaMemset(gs_chunkptr, 0., gs_chunk_size);
    // 真正把这块划分好大小的缓存用来定义成 GS_State
    // 这个结构体中 GS_State 每个变量对应的显存，都是 P*当前变量大小 = 总占用显存大小，是连续的P个之和；
    gs_State = GS_State::fromChunk(gs_chunkptr, numb_gs, numb_pix, numb_gs_max);
};

// 初始化图片计算阵列的数据
void Init_GPU_Array_CUDA(
    const int img_h, 
    const int img_w, 
    const int img_numb, 
    dim3& grids, 
    dim3& blocks
)
{
    grids = dim3((img_w + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X, 
                 (img_h + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y, 
                 img_numb);

    blocks = dim3(BLOCK_SIZE_X, 
                  BLOCK_SIZE_Y, 
                  1);
};