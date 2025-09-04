#pragma once
#include <cstdint>
#include <pybind11/pybind11.h>

namespace py = pybind11;

// 定义一个包装函数
// cudaDeviceSynchronize(): 强制 CPU 等待 GPU 执行完，便于立刻捕捉错误
// cudaGetErrorString(ret): 根据获取的错误 FLAG 打印对应的错误
#define CHECK_CUDA(A, debug) \
    A; if(debug) { \
    auto ret = cudaDeviceSynchronize(); \
    if (ret != cudaSuccess) { \
    std::cerr << "\n[CUDA ERROR] in " << __FILE__ << "\nLine " << __LINE__ << ": " << cudaGetErrorString(ret); \
    throw std::runtime_error(cudaGetErrorString(ret)); \
    } \
}

// 定义结构体, 存储计算需要的显存信息
struct GS_State
{
    // 前向反向计算数据
    float3* gs_conic_inv;           // 2D 协方差逆矩阵
    float3* pix_rgb;                // 最终渲染出图片的RGB颜色
    float* gs_radii;                // 2D 高斯投影回 2D 平面影响的最大半径
    float* fd_final_T;              // 前向传播计算得到的最终不透明度，做梯度反传时需要使用
    uint32_t* pix_gs_ids;           // 每个像素渲染的时候需要使用的高斯球ID；
    
    // 反向传播
    float3* bd_dL_dconic_inv;       // 输出的像素对每个高斯2D协方差逆
    float3* bd_dL_dgrgb;            // 损失函数对高斯椭球颜色的梯度
    float2* bd_dL_dgxy;             // 输出的像素对每个高斯2D均值位置
    float2* bd_dL_dpxy;             // 输出的像素对像素位置的梯度
    float* bd_dL_dopa;              // 损失函数对不透明度损失梯

    // 结构体重定义函数，根据预先计算的chunk，给P个数据（如P个高斯点）分配内存，然后返回结构体
    static GS_State fromChunk(char*& chunk, size_t numb_gs, size_t numb_pix, size_t numb_gs_max);
};

// 初始化几何存储数据块内存
void Init_GPU_Memory_CUDA(
    uint32_t numb_gs,
    uint32_t numb_pix, 
    uint32_t numb_gs_max, 
    GS_State& gs_State
);

// 初始化渲染的 grids 和 blocks
void Init_GPU_Array_CUDA(
    const int img_h, 
    const int img_w, 
    const int img_numb, 
    dim3& grids, 
    dim3& blocks
);