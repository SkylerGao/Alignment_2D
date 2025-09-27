#include <cstdint>

#include "cuda_config.h"
#include "render.h"

__global__ void Render_CUDA_FW(
    /////////////// 输入数据 ///////////////
    const int pix_numb_single,          // 单张图片的像素数量
    const int max_gs_in_tile,           // 每个tiles中高斯点的上限数量
    const int total_gs_numb,            // 当前高斯群高斯点的数量
    const int* gs_ids_in_pix,           // 每个像素应对应的高斯球ID [batch_numb, pix_numb, max_gs_in_tile]
    const float2*  pix_xy,              // patch当前像素位置 [batch_numb, pix_numb, 2]
    const uint32_t*  thread_s,          // 渲染图片的起始 Thread ID
    const uint32_t*  thread_e,          // 渲染图片的终点 Thread ID 
    const float*  gs_conic_inv,         // 高斯球协方差矩阵逆矩阵[N, 3]
    const float*  gs_rgbs,              // 高斯椭球的颜色 [N, 3]
    const float*  bg_color,             // 背景颜色 
    const float2*  gs_pos,              // 高斯椭球的中心位置 [batch_numb, gs_numb, 2]
    const float*  gs_opacity,           // 高斯椭球的透明度  
    /////////////// 输出数据 ///////////////
    float*  out_color,                  // [numb_patch, pix_numb, 3]
    float*  pix_T                       // [numb_patch, pix_numb, 1]
)
{
    // 获取当前线程的batch, 还有起始渲染和终止渲染的blockID
    uint32_t batch_idx = blockIdx.z;
    
    // 拿到当前的线程索引
    uint32_t t_s = thread_s[batch_idx];
    uint32_t t_e = thread_e[batch_idx];
    auto idx = cg::this_grid().thread_rank();
    if ((idx < t_s)||(idx >= t_e)) return;
    
    // 计算当前线程映射回保存像素内存的连续空间的索引
    // 注意，这里包含额外的线程信息 (未整除的Block内，额外线程)
    uint32_t rebuild_idx_single = idx - t_s;                                    //映射到一张图上
    // 这是按h-w索引的全局坐标，不是patch内的矩形区域像素
    uint32_t rebuild_idx = batch_idx * pix_numb_single + rebuild_idx_single;    //映射到全局图上
    // 获取当前的像素坐标
    float2 cur_pix_xy = pix_xy[rebuild_idx];
	// 初始化每个线程在渲染一个像素时需要用到的中间变量，它们是线程私有的, T代表当前像素的剩余透过率, 初始值是 1.0
    float T = 1.0f;
    // 颜色累加缓冲，大小是 CHANNELS（比如 3 表示 RGB，4 表示 RGBA）
    // C++ 初始化数组基本语法，所有数组的初始数值数据赋值为0
	float final_rgb[3] = {0., 0., 0.};
    // 直接渲染计算颜色
    for (int jj = 0; jj < max_gs_in_tile; jj++)
    {
        int cur_gs_idx = max_gs_in_tile*rebuild_idx + jj;
        int cur_gs_id = gs_ids_in_pix[cur_gs_idx];
        if (cur_gs_id < 0) continue;
        
        // 读取数据
        float cur_conic_inv_x = gs_conic_inv[3*cur_gs_id + 0];
        float cur_conic_inv_y = gs_conic_inv[3*cur_gs_id + 1];
        float cur_conic_inv_z = gs_conic_inv[3*cur_gs_id + 2];

        float cur_rgb_x = gs_rgbs[3*cur_gs_id + 0];
        float cur_rgb_y = gs_rgbs[3*cur_gs_id + 1];
        float cur_rgb_z = gs_rgbs[3*cur_gs_id + 2];
        
        float2 cur_gs_xy = gs_pos[batch_idx * total_gs_numb + cur_gs_id];
        float  cur_opa = gs_opacity[cur_gs_id];
        
        // printf("########################################### \n");
        // if (idx == 0)
        //     printf("\n RGB %f %f %f COV %f %f %f POS %f %f OPA %f ", cur_rgb_x, cur_rgb_y, cur_rgb_z, cur_conic_inv_x, cur_conic_inv_y, cur_conic_inv_z, cur_gs_xy.x, cur_gs_xy.y, cur_opa);
        // printf("########################################### \n");
        
        // if (idx == 0)
        //     printf("QQQQ %f %f %f %f \n", cur_gs_xy.x, cur_gs_xy.y, cur_pix_xy.x, cur_pix_xy.y);

        // 开始计算
        float2 dist = {(cur_gs_xy.x - cur_pix_xy.x) / 250, (cur_gs_xy.y - cur_pix_xy.y) / 250};
        float power = -0.5f * (cur_conic_inv_x * dist.x * dist.x + cur_conic_inv_z * dist.y * dist.y) - cur_conic_inv_y * dist.x * dist.y;
        if (power > 0.0f) continue;
        float alpha = min(0.99f, cur_opa * exp(power));
        if (alpha < 1.0f / 255.0f) continue;
        // test_T 表示不被遮挡的概率
        float test_T = T * (1 - alpha);
        if (test_T < 0.0001f) continue;
        // 累加颜色，features[collected_id[j]] 就是当前高斯的颜色向量
        final_rgb[0] += cur_rgb_x * alpha * T;
        final_rgb[1] += cur_rgb_y * alpha * T;
        final_rgb[2] += cur_rgb_z * alpha * T;
        // 更新透射率
        T = test_T;
    }
        
    // 把所有数据保存起来，存成输出变量 [batch_numb, pix_numb_single, 3]
    out_color[3 * rebuild_idx + 0] = final_rgb[0] + T * bg_color[0];
    out_color[3 * rebuild_idx + 1] = final_rgb[1] + T * bg_color[1];
    out_color[3 * rebuild_idx + 2] = final_rgb[2] + T * bg_color[2];
    pix_T[rebuild_idx] = T;
    
}

// 计算颜色梯度，并且保存在共享缓存
__forceinline__ __device__ void get_rgb_grad(
    // 输入参数
    const float* dL_dI,   // 损失函数对当前像素每个颜色通道的梯度
    const float alpha,    // 当前高斯点对该像素的遮挡贡献 alpha
    const float T,        // 当前像素的剩余透过率 T
    // 输出参数
    float* cur_dL_dgrgb    // 当前像素对每个高斯点颜色的梯度
)
{
    //////////////////// 颜色梯度公式的反传计算 ////////////////////
    // 颜色反传的梯度公式，将每个颜色的梯度信息保存到共享内存中, dL_drgb
    cur_dL_dgrgb[0] = dL_dI[0] * alpha * T;
    cur_dL_dgrgb[1] = dL_dI[1] * alpha * T;
    cur_dL_dgrgb[2] = dL_dI[2] * alpha * T;
}

// 计算透明度梯度，并且保存在共享缓存
__forceinline__ __device__ void get_opacity_grad(
    // 输入参数
    const float* dL_dI,       // 损失函数对当前像素每个颜色通道的梯度
    const float* cur_rgb,     // 当前处理高斯点的颜色
    const float* bg_rgb,      // 指定的背景场景颜色
    const float T,            // 当前像素的剩余透过率 T
    const float T_final,      // 前向计算过程算出的背景占据的透过率
    float gs_density,         // 当前像素点的高斯概率密度
    float cur_alpha,          // 当前高斯点对该像素的遮挡贡献 alpha
    // 输入并且需要更新的参数
    float* acc_rec,           // 当前高斯点之前的累计颜色 
    float* last_rgb,          // 上一个高斯点的颜色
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
    acc_rec[0] = last_alpha * last_rgb[0] + (1.f - last_alpha) * acc_rec[0];
    acc_rec[1] = last_alpha * last_rgb[1] + (1.f - last_alpha) * acc_rec[1];
    acc_rec[2] = last_alpha * last_rgb[2] + (1.f - last_alpha) * acc_rec[2];

    // 三个通道分别计算，然后求和，合并成一项， 梯度反传公式组成部分 2
    dL_dalpha_c1 = (cur_rgb[0] - acc_rec[0]) * dL_dI[0];
    dL_dalpha_c2 = (cur_rgb[1] - acc_rec[1]) * dL_dI[1];
    dL_dalpha_c3 = (cur_rgb[2] - acc_rec[2]) * dL_dI[2];
    dL_dalpha_b1 = bg_rgb[0] * dL_dI[0];
    dL_dalpha_b2 = bg_rgb[1] * dL_dI[1];
    dL_dalpha_b3 = bg_rgb[2] * dL_dI[2];
    // 梯度反传公式组成部分 3, 前景 + 背景
    dL_dalpha = T * (dL_dalpha_c1 + dL_dalpha_c2 + dL_dalpha_c3) - (T_final / (1.f - cur_alpha)) * (dL_dalpha_b1 + dL_dalpha_b2 + dL_dalpha_b3);
    // 最终合并公式
    dL_dopa = gs_density * dL_dalpha;
    
    // 更新 last_rgb
    last_rgb[0] = cur_rgb[0];
    last_rgb[1] = cur_rgb[1];
    last_rgb[2] = cur_rgb[2];
    // 更新 last_alpha
    last_alpha = cur_alpha;
}

// 计算透明度梯度，并且保存在共享缓存
__forceinline__ __device__ void get_gs_xy_grad(
    // 输入参数
    const float dL_dalpha,      // 透明度计算过程中的缓存变量
    const float gs_opa,         // 当前高斯点的不透明度
    const float gs_density,     // 当前像素点的高斯概率密度
    const float2 d_shift,       // 当前2D高斯中心到像素的偏移量
    const float* cur_conic_inv,   // 当前高斯点的2D协方差逆矩阵
    // 输出参数
    float& dL_dG,               // 当前 Loss 对当前高斯概率度的梯度
    float2& dL_dxy              // 当前像素对每个高斯椭球位置的梯度
)   
{
    // 求导公式中的中间项合并
    dL_dG = dL_dalpha * gs_opa;
    float dG_dx = gs_density * (-(cur_conic_inv[0] * d_shift.x + cur_conic_inv[1] * d_shift.y));
    float dG_dy = gs_density * (-(cur_conic_inv[2] * d_shift.y + cur_conic_inv[1] * d_shift.x));

    dL_dxy.x = dL_dG * dG_dx;
    dL_dxy.y = dL_dG * dG_dy;
}

// 计算颜色梯度，并且保存在共享缓存
__forceinline__ __device__ void get_pix_xy_grad(
    // 输入参数
    const float dL_dG,          // 透明度计算过程中的缓存变量
    const float gs_opa,         // 当前高斯点的不透明度
    const float gs_density,     // 当前像素点的高斯概率密度
    const float2 d_shift,       // 当前2D高斯中心到像素的偏移量
    const float* cur_conic_inv,   // 当前高斯点的2D协方差逆矩阵
    // 输出参数
    float2& dL_dxy              // 当前像素对每个高斯椭球位置的梯度
)   
{
    // 求导公式中的中间项合并
    float dG_dx = gs_density * (cur_conic_inv[0] * d_shift.x + cur_conic_inv[1] * d_shift.y);
    float dG_dy = gs_density * (cur_conic_inv[2] * d_shift.y + cur_conic_inv[1] * d_shift.x);

    dL_dxy.x = dL_dG * dG_dx;
    dL_dxy.y = dL_dG * dG_dy;
}


// 计算透明度梯度，并且保存在共享缓存
__forceinline__ __device__ void get_conic_grad(
    // 输入参数
    const float dL_dG,              // 损失对高斯体密度的梯度
    const float gs_density,         // 当前像素点的高斯概率密度
    const float2 d_shift,           // 当前2D高斯中心到像素的偏移量
    // 输出参数
    float* dL_dconic_inv           // 当前像素对每个高斯点颜色的梯度，保存在共享内存里
)   
{
    dL_dconic_inv[0] = -0.5f * gs_density * d_shift.x * d_shift.x * dL_dG;
    dL_dconic_inv[1] = -gs_density * d_shift.x * d_shift.y * dL_dG;
    dL_dconic_inv[2] = -0.5f * gs_density * d_shift.y * d_shift.y * dL_dG;
}


// 渲染核函数反向传播版本
__global__ void Render_CUDA_BW(
    /////////////// 输入数据 ///////////////
    const int pix_numb_single,          // 单张图片的像素数量
    const int total_gs_numb,            // 有效高斯点的数量
    const int max_gs_in_tile,           // 每个tiles中高斯点的上限数量
    const int* gs_ids_in_pix,           // 每个tiles中由近到远排序好的高斯球ID [batch_numb, tiles_numb, max_gs_in_tile]
    const float2*  pix_xy,              // patch当前像素位置 [batch_numb, pix_numb_single, 2]
    const uint32_t* thread_s,           // 渲染图片的起始 Thread ID
    const uint32_t* thread_e,           // 渲染图片的终点 Thread ID 
    const float*  gs_conic_inv,         // 高斯球协方差矩阵逆矩阵
    const float*  gs_rgbs,              // 高斯椭球的颜色
    const float*  bg_color,             // 背景颜色
    const float2*  gs_pos,              // 高斯椭球的中心位置
    const float*  gs_opacity,           // 高斯椭球的透明度
    const float*  in_final_T,           // 前向计算得到的累计透明度
    const float*  dL_dI,                // 输出的像素损失梯度
    
    /////////////// 输出数据 ///////////////
    float*  dL_dgrgb,                   // 损失函数对高斯椭球颜色的梯度
    float*  dL_dopa,                    // 损失函数对不透明度损失梯
    float2*  dL_dgxy,                   // 输出的像素对每个高斯2D均值位置
    float2*  dL_dpxy,                   // 输出的像素对每个像素位置
    float*  dL_dconic_inv               // 输出的像素对每个高斯2D协方差逆
)
{
    uint32_t batch_idx = blockIdx.z;
    // 获取当前线程的ID
    uint32_t t_s = thread_s[batch_idx];
    uint32_t t_e = thread_e[batch_idx];
    auto idx = cg::this_grid().thread_rank();
    if ((idx < t_s)||(idx >= t_e)) return;
    // 计算当前线程映射回保存像素内存的连续空间的索引
    // 注意，这里包含额外的线程信息 (未整除的Block内，额外线程)
    uint32_t rebuild_idx_single = idx - t_s;                                        //映射到一张图上
    uint32_t rebuild_idx = batch_idx * pix_numb_single + rebuild_idx_single;        //映射到全局图上
    // 拿取当前像素前向计算中的 T_final 数值
    const float cur_T_final = in_final_T[rebuild_idx];
    // 初始化高斯点透明度计算的几个缓存容器
    float T = cur_T_final;
    float last_alpha = 0.f;
    float accum_rec[3] = {0.f, 0.f, 0.f};
    float last_rgb[3] = {0.f, 0.f, 0.f};
    // 【check过】读取没有问题
    // 只有有效像素才会从外部传入的梯度数组读取值
    // 初始化当前像素的梯度容器(损失函数 -> 图像/像素颜色)
    float cur_dL_dI[3] = {0.f, 0.f, 0.f}; 
    // dL_dI 损失函数对每个像素颜色的梯度数组, 这是三个通道
    cur_dL_dI[0] = dL_dI[3*rebuild_idx + 0];
    cur_dL_dI[1] = dL_dI[3*rebuild_idx + 1];
    cur_dL_dI[2] = dL_dI[3*rebuild_idx + 2];

    // if (idx == 0)
    //     printf("GRAD %.10f %.10f %.10f \n", cur_dL_dI[0], cur_dL_dI[1], cur_dL_dI[2]);

    float2 cur_pix_xy = pix_xy[rebuild_idx];
    
    // if (idx == 0)
    //     printf("pos %.10f %.10f %.10f \n", cur_pix_xy.x, cur_pix_xy.y, cur_T_final);

    // 循环处理数据
    // 注意，这里需要倒序，从最后一个高斯球遍历
    for (int ii = (max_gs_in_tile - 1); ii >= 0; ii--)
    {   
        int cur_gs_idx = max_gs_in_tile * rebuild_idx + ii;
        int cur_gs_id = gs_ids_in_pix[cur_gs_idx];
        if (cur_gs_id < 0) continue;

        // 拿当前高斯的2D的坐标
        const float2 cur_gs_xy = gs_pos[batch_idx * total_gs_numb + cur_gs_id];
        // 计算偏移量
        const float2 dist = {(cur_gs_xy.x - cur_pix_xy.x) / 250, (cur_gs_xy.y - cur_pix_xy.y) / 250};
        // 拿当前高斯点的协方差
        const float cur_conic_inv[3] = {gs_conic_inv[3*cur_gs_id + 0], gs_conic_inv[3*cur_gs_id + 1], gs_conic_inv[3*cur_gs_id + 2]};
        // 拿当前高斯点的颜色
        const float cur_grgb[3] = {gs_rgbs[3*cur_gs_id + 0], gs_rgbs[3*cur_gs_id + 1], gs_rgbs[3*cur_gs_id + 2]};
        // 读取透明度
        const float cur_opa = gs_opacity[cur_gs_id];
        // 计算当前像素位置相对高斯中心的二维高斯分布指数部分
        // 对应3D-GS论文中高斯的指数部分
        const float power = -0.5f * (cur_conic_inv[0] * dist.x * dist.x + cur_conic_inv[2] * dist.y * dist.y) - cur_conic_inv[1] * dist.x * dist.y;
        
        // if (idx == 0)
        // {
        //     printf("gs_id %d power %f \n", gs_id, power);
        // }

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
        
        // if (idx == 0)
        //     printf("power %f G %f alpha %f\n", power, G, alpha);

        if(alpha < 1.0f / 255.0f) continue;
            
        // 更新透明度累计值 T（从后向前累积的透射率）
        // 如果 skip，T 不变；否则根据 alpha 更新透射率：T_new = T_old / (1 - alpha)
        T = T / (1.f - alpha);
        
        // 初始化当前轮梯度保存的临时数据缓存
        float cur_dL_dgrgb[3] = {0.f, 0.f, 0.f};
        float cur_dL_dconic_inv[3] = {0.f, 0.f, 0.f};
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
        get_rgb_grad(cur_dL_dI, alpha, T, cur_dL_dgrgb);

        //////////////// 计算损失函数对高斯球透明度的梯度 /////////////////
        //////////////// 计算损失函数对高斯球透明度的梯度 /////////////////
        //////////////// 计算损失函数对高斯球透明度的梯度 /////////////////                
        // 计算透明度梯度，并且保存在共享缓存
        get_opacity_grad(cur_dL_dI, cur_grgb, bg_color, T, cur_T_final, G, alpha, accum_rec, last_rgb, last_alpha,
                        // 这俩是输出变量 
                        cur_dL_dalpha, cur_dL_dopa);

        //////////////// 计算损失函数对高斯位置的梯度 /////////////////
        //////////////// 计算损失函数对高斯位置的梯度 /////////////////
        //////////////// 计算损失函数对高斯位置的梯度 /////////////////
        get_gs_xy_grad(cur_dL_dalpha, cur_opa, G, dist, cur_conic_inv, cur_dL_dG, cur_dL_dgxy); 

        //////////////// 计算损失函数对像素位置的梯度 /////////////////
        //////////////// 计算损失函数对像素位置的梯度 /////////////////
        //////////////// 计算损失函数对像素位置的梯度 /////////////////
        get_pix_xy_grad(cur_dL_dG, cur_opa, G, dist, cur_conic_inv, cur_dL_dpxy);

        //////////////// 计算损失函数对协方差的梯度 /////////////////
        //////////////// 计算损失函数对协方差的梯度 /////////////////
        //////////////// 计算损失函数对协方差的梯度 /////////////////
        get_conic_grad(cur_dL_dG, G, dist, cur_dL_dconic_inv);
        
        // --- 写回全局（逐分量 atomicAdd） ---
        // 高斯球的位置
        atomicAdd(&dL_dgxy[batch_idx * total_gs_numb + cur_gs_id].x, cur_dL_dgxy.x);
        atomicAdd(&dL_dgxy[batch_idx * total_gs_numb + cur_gs_id].y, cur_dL_dgxy.y);

        // 协方差
        atomicAdd(&dL_dconic_inv[3*cur_gs_id + 0], cur_dL_dconic_inv[0]);
        atomicAdd(&dL_dconic_inv[3*cur_gs_id + 1], cur_dL_dconic_inv[1]);
        atomicAdd(&dL_dconic_inv[3*cur_gs_id + 2], cur_dL_dconic_inv[2]);
        
        // 高斯透明度
        atomicAdd(&dL_dopa[cur_gs_id], cur_dL_dopa);
        
        // 高斯颜色
        atomicAdd(&dL_dgrgb[3*cur_gs_id + 0], cur_dL_dgrgb[0]);
        atomicAdd(&dL_dgrgb[3*cur_gs_id + 1], cur_dL_dgrgb[1]);
        atomicAdd(&dL_dgrgb[3*cur_gs_id + 2], cur_dL_dgrgb[2]);
        
        // 像素坐标梯度 dL/dpix 是 per-pixel（每个线程唯一写入），
        // 如果你是在 loop 中累加 local 变量，最后在 kernel 结束前写回即可（无须 atomic）。
        // 例如在循环里累加到 local_dL_dpix，并在循环外直接写回：
        /* 在循环外（每线程唯一写入） */
        dL_dpxy[rebuild_idx].x += cur_dL_dpxy.x;
        dL_dpxy[rebuild_idx].y += cur_dL_dpxy.y;  

    }
}
