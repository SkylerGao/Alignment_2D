#include <cstdint>

#include "cuda_config.h"
#include "render.h"

// __restrict__ 是 C/C++（以及 CUDA）里一个指针限定符（qualifier）, 它告诉编译器
// 这个指针是这个指针所指向内存的唯一入口，程序里不会通过其他指针访问这块内存。
// 上面这个声明有助于内存优化，具体的细节可以自己查；
__global__ void Render_CUDA_FW(
    /////////////// 输入数据 ///////////////
    const uint32_t __restrict__ batch_pix_numb,     // 像素数量
    const uint32_t __restrict__ total_gs_numb,      // 所有高斯点的数量
    const float2* __restrict__ pix_xy,              // patch当前像素位置
    const uint32_t* __restrict__ pix_gs_ids,        // 每颗像素对应的渲染需要的高斯球
    const float3* __restrict__ gs_conic_inv,        // 高斯球协方差矩阵逆矩阵
    const float3* __restrict__ gs_rgbs,             // 高斯椭球的颜色
    const float3* __restrict__ bg_color,            // 背景颜色
    const float2* __restrict__ gs_xy,               // 高斯椭球的中心位置
    const float* __restrict__ gs_opacity,           // 高斯椭球的透明度
    
    /////////////// 输出数据 ///////////////
    float3* __restrict__ out_color,
    float* __restrict__ our_final_T
)
{
    // 获取当前的block的索引ID
    auto grid = cg::this_grid();
    auto idx = grid.thread_rank();
    if (idx >= batch_pix_numb) return;
    
	// 初始化每个线程在渲染一个像素时需要用到的中间变量，它们是线程私有的
	// T 代表当前像素的剩余透过率, 初始值是 1.0
    float T = 1.0f;
    // 颜色累加缓冲，大小是 CHANNELS（比如 3 表示 RGB，4 表示 RGBA）
    // C++ 初始化数组基本语法，所有数组的初始数值数据赋值为0
	float3 final_rgb = {0., 0., 0.};    
    // 当前处理的像素点坐标
    float2 cur_pix_xy = pix_xy[idx];
   
    // 直接渲染计算颜色
    for (uint32_t i = 0; i < GS_BUFFER; i++)
    {
        // 如果当前ID有效 
        // 注意，这里ID必须是按照距离排序好的数据
        uint32_t gs_id = pix_gs_ids[GS_BUFFER * idx + i]; // 高斯球的ID
        // 跳过无效的高斯椭球
        if (gs_id > total_gs_numb) continue;
        // 读取数据
        float3 cur_conic_inv = gs_conic_inv[gs_id];
        float3 cur_rgbs = gs_rgbs[gs_id];
        float2 cur_gs_xy = gs_xy[gs_id];
        float  cur_opa = gs_opacity[gs_id];
        
        // printf("########################################### \n");
        // printf("OPA %f \n", cur_opa);
        // printf("XY %f %f \n", cur_gs_xy.x, cur_gs_xy.y);
        // printf("RGB %f %f %f \n", cur_rgbs.x, cur_rgbs.y, cur_rgbs.z);
        // printf("COV_INV %f %f %f \n", cur_conic_inv.x, cur_conic_inv.y, cur_conic_inv.z);
        // printf("########################################### \n");

        // 开始计算
        float2 dist = {cur_gs_xy.x - cur_pix_xy.x, cur_gs_xy.y - cur_pix_xy.y};
        float power = -0.5f * (cur_conic_inv.x * dist.x * dist.x + cur_conic_inv.z * dist.y * dist.y) - cur_conic_inv.y * dist.x * dist.y;
        if (power > 0.0f) continue;
        float alpha = min(0.99f, cur_opa * exp(power));
        if (alpha < 1.0f / 255.0f) continue;
        // test_T 表示不被遮挡的概率
        float test_T = T * (1 - alpha);
        if (test_T < 0.0001f) continue;
        // 累加颜色，features[collected_id[j]] 就是当前高斯的颜色向量
        final_rgb.x += cur_rgbs.x * alpha * T;
        final_rgb.y += cur_rgbs.y * alpha * T;
        final_rgb.z += cur_rgbs.z * alpha * T;
        // 更新透射率
        T = test_T;
    }
    // grid.sync();

    // 把所有数据保存起来，存成输出变量
    out_color[idx].x = final_rgb.x + T * bg_color[0].x;
    out_color[idx].y = final_rgb.y + T * bg_color[0].y;
    out_color[idx].z = final_rgb.z + T * bg_color[0].z;
    our_final_T[idx] = T;

    // printf("OUT_RGB %f %f %f CVCVCVCVCVCVCV \n", out_color->x, out_color->y, out_color->z);
}

// 归约辅助求和函数，使用模板实现，可以处理任意类型的列表
template <typename group_t, typename... Lists>
// group_t g 表示 CUDA Cooperative Groups 里的一个线程组（比如一个 thread_block）
// Lists... lists 可变参数模板，允许你一次传进多个数组（比如 dL_dmean2D_shared）
__device__ void render_cuda_reduce_sum(group_t g, Lists... lists) {
  int lane = g.thread_rank(); // 当前线程在 group 里的索引
  g.sync(); // 所有线程同步

  for (int i = g.size() / 2; i > 0; i /= 2) {
    (...,
     reduce_helper(lane, i, lists)); // Fold expression: apply reduce_helper for each list
    g.sync();
  }
}

// 计算颜色梯度，并且保存在共享缓存
__forceinline__ __device__ void get_rgb_grad(
    // 输入参数
    const uint32_t idx,   // 当前像素的索引
    const float3 dL_dI,   // 损失函数对当前像素每个颜色通道的梯度
    const float alpha,    // 当前高斯点对该像素的遮挡贡献 alpha
    const float T,        // 当前像素的剩余透过率 T
    // 输出参数
    float3& cur_dL_dgrgb    // 当前像素对每个高斯点颜色的梯度
)
{
    //////////////////// 颜色梯度公式的反传计算 ////////////////////
    // 颜色反传的梯度公式，将每个颜色的梯度信息保存到共享内存中, dL_drgb
    cur_dL_dgrgb.x = dL_dI.x * alpha * T;
    cur_dL_dgrgb.y = dL_dI.y * alpha * T;
    cur_dL_dgrgb.z = dL_dI.z * alpha * T;
}

// 计算透明度梯度，并且保存在共享缓存
__forceinline__ __device__ void get_opacity_grad(
    // 输入参数
    const uint32_t idx,       // 当前像素的索引
    const float3 dL_dI,       // 损失函数对当前像素每个颜色通道的梯度
    const float3 cur_rgb,     // 当前处理高斯点的颜色
    const float3 bg_rgb,      // 指定的背景场景颜色
    const float T,            // 当前像素的剩余透过率 T
    const float T_final,      // 前向计算过程算出的背景占据的透过率
    float gs_density,         // 当前像素点的高斯概率密度
    float cur_alpha,          // 当前高斯点对该像素的遮挡贡献 alpha
    // 输入并且需要更新的参数
    float3& acc_rec,          // 当前高斯点之前的累计颜色 
    float3& last_rgb,         // 上一个高斯点的颜色
    float& last_alpha,        // 上一个高斯点对该像素的遮挡贡献 alpha
    
    // 输出参数
    float& dL_dalpha,         // 中间梯度缓存，后续其他计算需要
    float& dL_dopa            // 当前像素对每个高斯点颜色的梯度
)         
{   
    // 一些缓存容器
    float dL_dalpha_c1 = 0.f;
    float dL_dalpha_c2 = 0.f;
    float dL_dalpha_c3 = 0.f;
    float dL_dalpha_b1 = 0.f;
    float dL_dalpha_b2 = 0.f;
    float dL_dalpha_b3 = 0.f;
    
    // 计算后方所有高斯球的颜色累计和，梯度反传公式组成部分 1
    acc_rec.x = last_alpha * last_rgb.x + (1.f - last_alpha) * acc_rec.x;
    acc_rec.y = last_alpha * last_rgb.y + (1.f - last_alpha) * acc_rec.y;
    acc_rec.z = last_alpha * last_rgb.z + (1.f - last_alpha) * acc_rec.z;

    // 三个通道分别计算，然后求和，合并成一项， 梯度反传公式组成部分 2
    dL_dalpha_c1 = (cur_rgb.x - acc_rec.x) * dL_dI.x;
    dL_dalpha_c2 = (cur_rgb.y - acc_rec.y) * dL_dI.y;
    dL_dalpha_c3 = (cur_rgb.z - acc_rec.z) * dL_dI.z;
    dL_dalpha_b1 = bg_rgb.x * dL_dI.x;
    dL_dalpha_b2 = bg_rgb.y * dL_dI.y;
    dL_dalpha_b3 = bg_rgb.z * dL_dI.z;
    // 梯度反传公式组成部分 3, 前景 + 背景
    dL_dalpha = T * (dL_dalpha_c1 + dL_dalpha_c2 + dL_dalpha_c3) - (T_final / (1.f - cur_alpha)) * (dL_dalpha_b1 + dL_dalpha_b2 + dL_dalpha_b3);
    // 最终合并公式
    dL_dopa = gs_density * dL_dalpha;
    
    // 更新 last_rgb
    last_rgb.x = cur_rgb.x;
    last_rgb.y = cur_rgb.y;
    last_rgb.z = cur_rgb.z;
    // 更新 last_alpha
    last_alpha = cur_alpha;
}

// 计算透明度梯度，并且保存在共享缓存
__forceinline__ __device__ void get_gs_xy_grad(
    // 输入参数
    const uint32_t idx,         // 当前像素的索引
    const float dL_dalpha,      // 透明度计算过程中的缓存变量
    const float gs_opa,         // 当前高斯点的不透明度
    const float gs_density,     // 当前像素点的高斯概率密度
    const float2 d_shift,       // 当前2D高斯中心到像素的偏移量
    const float3 cur_cov_inv,   // 当前高斯点的2D协方差逆矩阵
    // 输出参数
    float& dL_dG,               // 当前 Loss 对当前高斯概率度的梯度
    float2& dL_dxy              // 当前像素对每个高斯椭球位置的梯度
)   
{
    // 求导公式中的中间项合并
    dL_dG = dL_dalpha * gs_opa;
    float dG_dx = gs_density * (-(cur_cov_inv.x * d_shift.x + cur_cov_inv.y * d_shift.y));
    float dG_dy = gs_density * (-(cur_cov_inv.z * d_shift.y + cur_cov_inv.y * d_shift.x));

    dL_dxy.x = dL_dG * dG_dx;
    dL_dxy.y = dL_dG * dG_dy;
}

// 计算颜色梯度，并且保存在共享缓存
__forceinline__ __device__ void get_pix_xy_grad(
    // 输入参数
    const uint32_t idx,         // 当前像素的索引
    const float dL_dG,          // 透明度计算过程中的缓存变量
    const float gs_opa,         // 当前高斯点的不透明度
    const float gs_density,     // 当前像素点的高斯概率密度
    const float2 d_shift,       // 当前2D高斯中心到像素的偏移量
    const float3 cur_cov_inv,   // 当前高斯点的2D协方差逆矩阵
    // 输出参数
    float2& dL_dxy              // 当前像素对每个高斯椭球位置的梯度
)   
{
    // 求导公式中的中间项合并
    float dG_dx = gs_density * (cur_cov_inv.x * d_shift.x + cur_cov_inv.y * d_shift.y);
    float dG_dy = gs_density * (cur_cov_inv.z * d_shift.y + cur_cov_inv.y * d_shift.x);

    dL_dxy.x = dL_dG * dG_dx;
    dL_dxy.y = dL_dG * dG_dy;
}


// 计算透明度梯度，并且保存在共享缓存
__forceinline__ __device__ void get_conic_grad(
    // 输入参数
    const uint32_t idx,             // 当前像素的索引
    const float dL_dG,              // 损失对高斯体密度的梯度
    const float gs_density,         // 当前像素点的高斯概率密度
    const float2 d_shift,           // 当前2D高斯中心到像素的偏移量
    // 输出参数
    float3& dL_dconic_inv           // 当前像素对每个高斯点颜色的梯度，保存在共享内存里
)   
{
    dL_dconic_inv.x = -0.5f * gs_density * d_shift.x * d_shift.x * dL_dG;
    dL_dconic_inv.y = -gs_density * d_shift.x * d_shift.y * dL_dG;
    dL_dconic_inv.z = -0.5f * gs_density * d_shift.y * d_shift.y * dL_dG;
}

// 渲染核函数反向传播版本， __launch_bounds__(BLOCK_X * BLOCK_Y) 这个前缀告诉编译器该核函数的最大线程块大小
// __restrict__ 是 C/C++（以及 CUDA）里一个指针限定符（qualifier）, 它告诉编译器
// 这个指针是这个指针所指向内存的唯一入口，程序里不会通过其他指针访问这块内存。
// 上面这个声明有助于内存优化，具体的细节可以自己查；
__global__ void  Render_CUDA_BW(
    /////////////// 输入数据 ///////////////
    const uint32_t __restrict__ batch_pix_numb,     // 像素数量
    const uint32_t __restrict__ total_gs_numb,      // 所有高斯点的数量
    const float2* __restrict__ pix_xy,              // patch当前像素位置
    const uint32_t* __restrict__ pix_gs_ids,        // 每颗像素对应的渲染需要的高斯球
    const float3* __restrict__ gs_conic_inv,        // 高斯球协方差矩阵逆矩阵
    const float3* __restrict__ gs_rgbs,             // 高斯椭球的颜色
    const float3* __restrict__ bg_color,            // 背景颜色
    const float2* __restrict__ gs_xy,               // 高斯椭球的中心位置
    const float* __restrict__ gs_opacity,           // 高斯椭球的透明度
    const float* __restrict__ in_final_T,           // 前向计算得到的累计透明度
    const float3* __restrict__ dL_dI,               // 输出的像素损失梯度
    
    /////////////// 输出数据 ///////////////
    float3* __restrict__ dL_dgrgb,            // 损失函数对高斯椭球颜色的梯度
    float* __restrict__ dL_dopa,              // 损失函数对不透明度损失梯
    float2* __restrict__ dL_dgxy,             // 输出的像素对每个高斯2D均值位置
    float2* __restrict__ dL_dpxy,             // 输出的像素对每个像素位置
    float3* __restrict__ dL_dconic_inv        // 输出的像素对每个高斯2D协方差逆
)
{
    // 获取当前的block的索引ID
    auto grid = cg::this_grid();
    auto idx = grid.thread_rank();
    if (idx >= batch_pix_numb) return;
    
    // 拿取当前像素前向计算中的 T_final 数值
    const float cur_T_final = in_final_T[idx];
    
    // 初始化高斯点透明度计算的几个缓存容器
    float T = cur_T_final;
    float last_alpha = 0.f;
    float3 accum_rec = {0.f};
    float3 last_rgb = {0.f};

    // 只有有效像素才会从外部传入的梯度数组读取值
    // 初始化当前像素的梯度容器(损失函数 -> 图像/像素颜色)
    float3 cur_dL_dI = {0}; 
    // dL_dI 损失函数对每个像素颜色的梯度数组, 这是三个通道
    cur_dL_dI.x = dL_dI[idx].x;
    cur_dL_dI.y = dL_dI[idx].y;
    cur_dL_dI.z = dL_dI[idx].z;
    // 获取当前像素的坐标
    float2 cur_pix_xy = pix_xy[idx];
    
    // 循环处理数据
    // 注意，这里需要倒序，从最后一个高斯球遍历
    for (int i = (GS_BUFFER - 1); i >= 0; i--)
    {
        // 高斯球的ID 
        uint32_t gs_id = pix_gs_ids[GS_BUFFER * idx + i];
        // printf("IDX %lu, GS_ID %u CI %d \n", idx, gs_id, i);

        // 如果ID在索引范围内
        if (gs_id < total_gs_numb)
        {
            // 拿当前高斯的2D的坐标
            const float2 cur_gs_xy = gs_xy[gs_id];
            // 计算偏移量
            const float2 dist = {cur_gs_xy.x - cur_pix_xy.x, cur_gs_xy.y - cur_pix_xy.y};
            // 拿当前高斯点的协方差
            const float3 cur_cov_inv = gs_conic_inv[gs_id];
            // 拿当前高斯点的颜色
            const float3 cur_rgb = gs_rgbs[gs_id];
            // 读取透明度
            const float cur_opa = gs_opacity[gs_id];
            // 计算当前像素位置相对高斯中心的二维高斯分布指数部分
            // 对应3D-GS论文中高斯的指数部分
            const float power = -0.5f * (cur_cov_inv.x * dist.x * dist.x + cur_cov_inv.z * dist.y * dist.y) - cur_cov_inv.y * dist.x * dist.y;
            
            // printf("########################################### \n");
            // printf("OPA %f \n", cur_opa);
            // printf("XY %f %f \n", cur_gs_xy.x, cur_gs_xy.y);
            // printf("RGB %f %f %f \n", cur_rgb.x, cur_rgb.y, cur_rgb.z);
            // printf("COV_INV %f %f %f \n", cur_cov_inv.x, cur_cov_inv.y, cur_cov_inv.z);
            // printf("########################################### \n");

            // 当 power > 0.0f 时，指数会大于 1，这在高斯概率分布里是不可能的(中心点才是最大值 1)
            if (power > 0.0f) continue;

            // 计算当前高斯球对该像素的遮挡贡献，对应高斯论文中公式2的alpha
            // exp(power)是2D高斯的公式
            // 因为power是个计算出来的常数，所以2D高斯公式此时也变成了常数，表示该高斯点对当前像素的概率密度；
            // 这个概率密度决定了当前高斯球对该像素的贡献程度，距离渲染像素越远，概率密度越低，距离越近，概率密度越高；
            // 高斯球自己有个不透明度，这个不透明度更多了感觉类似于一个调整系数，调整概率密度的缩放比率，让其适应体渲染公式；
            // 这两个相乘，表示最终的透明度
            // 最大取 0.99
            // 注意：这部分的计算直接替代了NeRF中体密度*采样距离的部分计算alpha明显算力小了很多，可能是快的原因
            const float G = exp(power);
            const float alpha = min(0.99f, cur_opa * G);
            if(alpha < 1.0f / 255.0f) continue;

            // 更新透明度累计值 T（从后向前累积的透射率）
            // 如果 skip，T 不变；否则根据 alpha 更新透射率：T_new = T_old / (1 - alpha)
            T = T / (1.f - alpha);
            
            // 初始化当前轮梯度保存的临时数据缓存
            float3 cur_dL_dgrgb = {0.0f};
            float3 cur_dL_dconic_inv = {0.0f};
            float2 cur_dL_dgxy = {0.0f};
            float2 cur_dL_dpxy = {0.0f};
            float  cur_dL_dopa = 0.0f;
            float  cur_dL_dalpha = 0.0f;
            float  cur_dL_dG = 0.0f;
            
            //////////////// 计算损失函数对颜色的梯度 /////////////////
            //////////////// 计算损失函数对颜色的梯度 /////////////////
            //////////////// 计算损失函数对颜色的梯度 /////////////////
            // 计算颜色 RGB 的梯度
            // cur_dL_dI 从损失函数计算过来的，当前线程对应像素的梯度
            get_rgb_grad(idx, cur_dL_dI, alpha, T, cur_dL_dgrgb);
            
            //////////////// 计算损失函数对高斯球透明度的梯度 /////////////////
            //////////////// 计算损失函数对高斯球透明度的梯度 /////////////////
            //////////////// 计算损失函数对高斯球透明度的梯度 /////////////////                
            // 计算透明度梯度，并且保存在共享缓存
            get_opacity_grad(idx, cur_dL_dI, cur_rgb, bg_color[0], T, cur_T_final, G, alpha, accum_rec, last_rgb, last_alpha,
                            // 这俩是输出变量 
                            cur_dL_dalpha, cur_dL_dopa);

            //////////////// 计算损失函数对高斯位置的梯度 /////////////////
            //////////////// 计算损失函数对高斯位置的梯度 /////////////////
            //////////////// 计算损失函数对高斯位置的梯度 /////////////////
            get_gs_xy_grad(idx, cur_dL_dalpha, cur_opa, G, dist, cur_cov_inv, cur_dL_dG, cur_dL_dgxy); 

            //////////////// 计算损失函数对像素位置的梯度 /////////////////
            //////////////// 计算损失函数对像素位置的梯度 /////////////////
            //////////////// 计算损失函数对像素位置的梯度 /////////////////
            get_pix_xy_grad(idx, cur_dL_dG, cur_opa, G, dist, cur_cov_inv, cur_dL_dpxy);

            //////////////// 计算损失函数对协方差的梯度 /////////////////
            //////////////// 计算损失函数对协方差的梯度 /////////////////
            //////////////// 计算损失函数对协方差的梯度 /////////////////
            get_conic_grad(idx, cur_dL_dG, G, dist, cur_dL_dconic_inv);
            
            // --- 写回全局（逐分量 atomicAdd） ---
            // 高斯球的位置
            atomicAdd(&dL_dgxy[gs_id].x, cur_dL_dgxy.x);
            atomicAdd(&dL_dgxy[gs_id].y, cur_dL_dgxy.y);

            // 协方差
            atomicAdd(&dL_dconic_inv[gs_id].x, cur_dL_dconic_inv.x);
            atomicAdd(&dL_dconic_inv[gs_id].y, cur_dL_dconic_inv.y);
            atomicAdd(&dL_dconic_inv[gs_id].z, cur_dL_dconic_inv.z);
            
            // 高斯透明度
            atomicAdd(&dL_dopa[gs_id], cur_dL_dopa);
            
            // printf("ACSCSCSC %f %f %f \n", cur_dL_dgrgb.x, cur_dL_dgrgb.y, cur_dL_dgrgb.z);
            // 高斯颜色
            atomicAdd(&dL_dgrgb[gs_id].x, cur_dL_dgrgb.x);
            atomicAdd(&dL_dgrgb[gs_id].y, cur_dL_dgrgb.y);
            atomicAdd(&dL_dgrgb[gs_id].z, cur_dL_dgrgb.z);
            
            // 像素坐标梯度 dL/dpix 是 per-pixel（每个线程唯一写入），
            // 如果你是在 loop 中累加 local 变量，最后在 kernel 结束前写回即可（无须 atomic）。
            // 例如在循环里累加到 local_dL_dpix，并在循环外直接写回：
            /* 在循环外（每线程唯一写入） */
            dL_dpxy[idx].x += cur_dL_dpxy.x;
            dL_dpxy[idx].y += cur_dL_dpxy.y;  
        }
    }
}
