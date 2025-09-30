#include <cub/cub.cuh>
#include <inttypes.h> 

#include "cuda_config.h"
// #include "init_memory.h"
#include "gs_operation.h"

// 处理高斯点, 计算每个高斯点的分类
__global__ void Process_GS_Classify(
    // 输入数据
    const int numb_gs,            // 所有高斯点的数量
    const int numb_patch,         // 所有Patch的数量
    const int p_h,                // patch 的高 
    const int p_w,                // patch 的宽
    const int tiles_nx,           // tiles 水平方向的数量
    const int tiles_ny,           // tiles 垂直方向的数量
    const float* tiles_x,         // tiles 的水平中心坐标
    const float* tiles_y,         // tiles 的垂直中心坐标
    const float2* gs_in_patch,    // 所有高斯点的位置
    //输出数据
    int* gs_infos                 // tensor尺寸[gs_numb, patch_numb, 2]
)
{
    // 获取当前线程的ID, 超过总像素数量就返回
    auto idx = cg::this_grid().thread_rank();
    if (idx >= numb_gs) return;

    // 循环盘点当前高斯点的情况
    for (int ii = 0; ii < numb_patch; ii++)
    {   
        // 拿到当前线程的高斯点
        float2 cur_batch_gs = gs_in_patch[ii*numb_gs + idx];    
        int count_flag = 0;
        int x_index = 0;
        int y_index = 0;
        int pad_flag = 0;
        // tiles 的 X 坐标
        for (int jj = 0; jj < tiles_nx; jj++)
        {
            float cur_st_x = tiles_x[jj];
            float cur_ed_x = tiles_x[jj + 1];
            if ((cur_batch_gs.x >= cur_st_x) && (cur_batch_gs.x < cur_ed_x))
            {
                x_index = jj;
                count_flag += 1;
                if ((cur_batch_gs.x < 0) || (cur_batch_gs.x > p_w))
                    pad_flag += 1;
            }
        }
        
        // tiles 的 Y 坐标
        for (int kk = 0; kk < tiles_ny; kk++)
        {
            float cur_st_y = tiles_y[kk];
            float cur_ed_y = tiles_y[kk + 1];
            if ((cur_batch_gs.y >= cur_st_y) && (cur_batch_gs.y < cur_ed_y))
            {
                y_index = kk;
                count_flag += 1;
                if ((cur_batch_gs.y < 0) || (cur_batch_gs.y > p_h))
                    pad_flag += 1;
            }
        }
        
        if (count_flag == 2)
        {
            // [当前高斯点是否碰触当前patch | 当前触碰patch的编号(维度2) | 是否是pad中的高斯点]
            int info_id = idx * numb_patch + ii;
            gs_infos[3*info_id + 0] = 1.;
            int tile_id = y_index * tiles_nx + x_index;
            gs_infos[3*info_id + 1] = tile_id;
            // 是否是pad中的高斯点
            if (pad_flag > 0)
                gs_infos[3*info_id + 2] = 1;
            else
                gs_infos[3*info_id + 2] = 0;
        }
    }
}

// 处理高斯点：
// 生成每个高斯椭球的ID
// 生成每个高斯椭球的影响半径
// 线程数: 高斯点数量
__global__ void Process_GS_Radii(
    //输入数据
    const int gs_numb,                // 所有高斯点的数量
    const float max_img_l,            // 图像长宽中较长的一边
    const float* in_conic,           // 当前高斯椭球的协方差
    //输出数据
    float* gs_conic_inv,             // 当前高斯椭球的逆协方差
    float* gs_radii                   // 当前高斯椭球的影响半径
)
{
    // 获取当前线程的ID, 超过总像素数量就返回
    auto idx = cg::this_grid().thread_rank();
    if (idx >= gs_numb) return;
    
    // 找到当前的协方差数据
    float cur_conic_x = in_conic[3 * idx + 0];
    float cur_conic_y = in_conic[3 * idx + 1];
    float cur_conic_z = in_conic[3 * idx + 2];

    float det = (cur_conic_x * cur_conic_z - cur_conic_y * cur_conic_y);   // 行列式计算公式
    // 行列式等于0，意味着当前这个GS球退化成了点，或者直线，已经不可用了，需要抛弃；
    if (det == 0.0f) return;
    // 这里面有一个二维矩阵矩阵逆矩阵的通用计算公式，跟元素和行列式相关
    // 协方差矩阵的逆矩阵依然对称，为了节省内存，依然只存储3个变量就行，对应矩阵元素的顺序是：
    // [0,0], [0, 1]([1, 0]), [1, 1]
    
    float det_inv = 1.f / det;
    float3 cur_conic_inv = {cur_conic_z * det_inv, -cur_conic_y * det_inv, cur_conic_x * det_inv};
    // 估算二维高斯在归一化图像平面上的覆盖范围，并生成一个最大半径；
    // 2D协方差矩阵的两个特征值表示2D椭圆的方差，开根号表示椭圆的两个半轴长度；
    // 计算二维协方差矩阵的特征值, 二维方阵协方差计算等价于解一元二次方程，有通用求根计算公式；
    // lambda1, lambda2 就是用求根公式解出来的两个特征值
    
    float mid = 0.5f * (cur_conic_x + cur_conic_z);
    // max(0.1f, mid * mid - det) 防止数值不稳定
    float lambda1 = mid + sqrt(max(0.1f, mid * mid - det)); // 计算一元二次方程根的公式
    float lambda2 = mid - sqrt(max(0.1f, mid * mid - det)); // 计算一元二次方程根的公式
    // 用3倍长轴距离，控制影响像素的范围
    float cur_radius = 3.f * sqrt(max(lambda1, lambda2));

    // 保存数据
    gs_conic_inv[3 * idx + 0] = cur_conic_inv.x;
    gs_conic_inv[3 * idx + 1] = cur_conic_inv.y;
    gs_conic_inv[3 * idx + 2] = cur_conic_inv.z;
    gs_radii[idx] = cur_radius / max_img_l;
    // gs_radii[idx] = cur_radius;

}

// 统计每个patch的每个tiles有多少个高斯点：
// gs_in_tiles 每个高斯点在每个patch中占据的tile ID: [gs_numb, patch_numb] 
// numb_gs_in_tiles: [patch_numb, numb_tiles]
__global__ void Statistic_GS_in_Tiles(
    //输入数据
    const int gs_numb,
    const int patch_numb,
    const int numb_tiles,
    const int* gs_in_tiles,        
    //输出数据
    int* numb_gs_in_tiles
)
{
    // 获取当前线程的ID, 超过总像素数量就返回
    auto idx = cg::this_grid().thread_rank();
    if (idx >= gs_numb) return;
    
    for (int ii = 0; ii < patch_numb; ii++)
    {
        int cur_tile_id = gs_in_tiles[idx * patch_numb + ii];
        if (cur_tile_id >= 0)
        {
            // 计算全局写入位置
            int out_idx = ii * numb_tiles + cur_tile_id;
            // 使用原子加法，避免竞争
            atomicAdd(&numb_gs_in_tiles[out_idx], 1.0f);
        }
    }
}


// 统计每个patch的每个tiles具体的高斯点ID都有哪些：
// gs_in_tiles: [gs_numb, patch_numb]
// gs_ids: [gs_numb]
// counter: [patch_numb, numb_tiles]
__global__ void Statistic_ID_in_Tiles(
    //输入数据
    const int numb_gs,
    const int numb_patch,
    const int numb_tiles,
    const int max_numb,
    const int* gs_in_tiles,
    const int* gs_ids,
    int* counter, // [numb_patch, numb_tiles]
    //输出数据
    int* id_gs_in_tiles // [patch_numb, tile_numb_y*tile_numb_x, max_pts_numb]
)
{
    // 获取当前线程的ID, 超过总像素数量就返回
    auto idx = cg::this_grid().thread_rank();
    if (idx >= numb_gs) return;
    
    for (int ii = 0; ii < numb_patch; ii ++)
    {   
        // gs_in_tiles: 每个高斯点在当前patch的哪个tiles里
        // 如果是 -1, 表示不在当前tiles中
        int cur_tile_id = gs_in_tiles[idx * numb_patch + ii];
        if (cur_tile_id < 0)
            continue;
        // gs_ids: 每个高斯点自己的ID是多少
        int cur_gs_id = gs_ids[idx];
        // 当前线程应该写入第几个存ID的buffer
        int shift_buffer_id = atomicAdd(&counter[ii * numb_tiles + cur_tile_id], 1);
        // 计算全局写入位置
        int out_idx = (ii * numb_tiles + cur_tile_id) * max_numb + shift_buffer_id;
        
        // if (idx == 90)
        //     printf("\n XXXXX %d %d %d %d %d \n", ii, numb_tiles, cur_tile_id, max_numb, shift_buffer_id);

        // 指定位置写入相应的ID
        if (shift_buffer_id < max_numb)
            id_gs_in_tiles[out_idx] = cur_gs_id;
    }
}


// 整理每个tiles中包含的高斯点ID是哪些
// gs_ids:[gs_numb, patch_numb]
// numb_gs_in_tiles:[patch_numb, tiles_y, tiles_x]
// 线程数量: 像素数
__global__ void Process_GS_ID_in_Pix(
    //输入数据
    const int gs_numb,
    const int patch_numb,
    const int numb_tx,
    const int numb_ty,
    const int* gs_ids,        
    //输出数据
    int* numb_gs_in_tiles
)
{
    // 获取当前线程的ID, 超过总像素数量就返回
    auto idx = cg::this_grid().thread_rank();
    if (idx >= gs_numb) return;
    
    for (int ii = 0; ii < patch_numb; ii++)
    {
        int cur_tile_id = gs_ids[idx * patch_numb + ii];
        // 计算全局写入位置
        int out_idx = ii * (numb_tx * numb_ty) + cur_tile_id;
        // 使用原子加法，避免竞争
        atomicAdd(&numb_gs_in_tiles[out_idx], 1.0f);
    }
}

// 对每个patch，每个tiles中的ID进行排序
// gs_id_in_tiles: [patch, tiles_numb, max_numb]
// gs_sort_id_buffer: [patch, tiles_numb, max_numb]
// gs_dist_buffer: [patch, tiles_numb, max_numb]
// gs_proj_pos: [N, 2]
// tiles_center: [patch, tiles_numb, 2]
// 线程数: [patch_numb, tiles_numb]
__global__ void Generate_Dist_and_ID_in_Tiles(
    //输入数据
    const int max_numb,
    const int tiles_numb,
    const int* gs_id_in_tiles,
    const float2* gs_proj_pos,
    const float2* tiles_center,
    // 输出数据
    int* gs_id_buffer,
    float* gs_dist_buffer
)
{
    auto patch_id = blockIdx.x;
    auto block = cg::this_thread_block();
    auto tile_id = block.thread_rank();
    if (tile_id >= tiles_numb) return;

    // 拿到当前tiles的中心坐标
    float2 cur_tile_center = tiles_center[patch_id * tiles_numb + tile_id];
    
    for (int ii = 0; ii < max_numb; ii++)
    {
        int mem_idx = (patch_id * tiles_numb + tile_id) * max_numb + ii;
        // 按顺序拿到当前tile存储的高斯点ID
        int cur_gs_id = gs_id_in_tiles[mem_idx];
        
        // 如果是填充的空位-1数值
        if (cur_gs_id < 0) 
        {
            // 填充一个超级大的数据
            gs_dist_buffer[mem_idx] = 1e30f;
            gs_id_buffer[mem_idx] = -1;
        }
        else
        {
            // 拿到当前高斯点的位置
            float2 pos = gs_proj_pos[cur_gs_id];
            float dx = cur_tile_center.x - pos.x;
            float dy = cur_tile_center.y - pos.y;
            // 计算两点间的距离平方
            gs_dist_buffer[mem_idx] = dx * dx + dy * dy;
            gs_id_buffer[mem_idx]   = cur_gs_id;
        }
        
        // if (tile_id == 0)
        // {
        //     printf("NNNN %d %f %d\n", cur_gs_id, gs_dist_buffer[mem_idx], gs_id_buffer[mem_idx]);
        // }
    }
}

// gs_id_in_tiles: [patch, tiles_numb, max_numb]
// tiles_grids: [patch, pix_numb_single, max_numb]
// pix_grids: [patch, pix_numb_single, 2]
// gs_id_buffer: [patch, pix_numb_single, max_numb]
// gs_dist_buffer: [patch, pix_numb_single, max_numb]
// 线程数: [grids, blocks]
__global__ void Generate_Dist_and_ID_in_Pix(
    //输入数据
    const int cat_max_numb,
    const int pix_numb_single,
    const int tiles_numb,
    const int* gs_id_in_tiles,
    const int* tiles_grids,
    const uint32_t* thread_s,
    const uint32_t* thread_e,
    const float2* gs_proj_pos,
    const float2* pix_grids,
    // 输出数据
    int* gs_id_buffer,
    float* gs_dist_buffer
)
{
    int patch_idx = blockIdx.z;
    int idx = cg::this_grid().thread_rank();
    int t_s = thread_s[patch_idx];
    int t_e = thread_e[patch_idx];
    if ((idx < t_s)||(idx >= t_e)) return;

    // 像素的索引
    int rebuild_idx_single = idx - t_s;                                        //映射到一张图上
    int rebuild_idx = patch_idx * pix_numb_single + rebuild_idx_single;        //映射到全局图上
    
    // 获取像素和当前像素所在的tile ID
    float2 cur_pix = pix_grids[rebuild_idx];
    int cur_tile_id = tiles_grids[rebuild_idx];
    
    for (int ii = 0; ii < cat_max_numb; ii++)
    {
        // tile中的高斯ID索引
        int mem_idx_in_tile = (patch_idx * tiles_numb + cur_tile_id) * cat_max_numb + ii;
        // 像素中的索引
        int mem_idx_in_pix = rebuild_idx * cat_max_numb + ii;
        // 按顺序拿到当前tile存储的高斯点ID
        int cur_gs_id = gs_id_in_tiles[mem_idx_in_tile];

        // 如果是填充的空位-1数值
        if (cur_gs_id < 0) 
        {
            // 填充一个超级大的数据
            // 注意需要切回像素索引
            gs_dist_buffer[mem_idx_in_pix] = 1e30f;
            gs_id_buffer[mem_idx_in_pix] = -1;
        }
        else
        {
            // 拿到当前高斯点的位置
            float2 pos = gs_proj_pos[cur_gs_id];
            float dx = cur_pix.x - pos.x;
            float dy = cur_pix.y - pos.y; 
            // 计算两点间的距离平方
            gs_dist_buffer[mem_idx_in_pix] = dx * dx + dy * dy;
            gs_id_buffer[mem_idx_in_pix]   = cur_gs_id;

            // if (cur_gs_id == 3)
            //     printf("\n %d %d %f %f %f \n", mem_idx, cur_tile_id, cur_pix.x, cur_pix.y, dx*dx+dy*dy);

        }
        
        // if (tile_id == 0)
        // {
        //     printf("NNNN %d %f %d\n", cur_gs_id, gs_dist_buffer[mem_idx], gs_id_buffer[mem_idx]);
        // }
    }
}



// 对每个像素分配高斯点ID
// patch_grids: [patch, h*w, max_numb]
// sorted_id_in_tiles: [patch, tiles_numb, max_numb]
// 输出
// gs_ids_in_pix: [patch, pix_numb, max_numb]
__global__ void Broadcast_ID_to_All(
    //输入数据
    const int pix_numb_single,          // 单张图片的像素数量
    const int max_numb,                 // 每个像素点分配的最大高斯点数量
    const int tx_numb,                  // x方向tile数量
    const int ty_numb,                  // y方向tile数量
    const uint32_t* thread_s,           // 渲染图片的起始 Thread ID
    const uint32_t* thread_e,           // 渲染图片的终点 Thread ID
    const float* ruler_x,
    const float* ruler_y, 
    const float2* patch_grids,          // 渲染图片的终点 Thread ID
    const int* sorted_id_in_tiles,
    // 输出数据
    int* gs_ids_in_pix
)
{
    // 获取当前线程的ID
    uint32_t batch_idx = blockIdx.z;
    // 判定当前block是否是有效的block
    // //  gridDim.x:30,  gridDim.y:23
    // uint32_t block_idx = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
    // 获取当前线程的ID, 超过总像素数量就返回
    auto idx = cg::this_grid().thread_rank();

    uint32_t t_s = thread_s[batch_idx];
    uint32_t t_e = thread_e[batch_idx];
    if ((idx < t_s)||(idx >= t_e)) return;

    // 计算当前线程映射回保存像素内存的连续空间的索引
    // 注意，这里包含额外的线程信息 (未整除的Block内，额外线程)
    uint32_t rebuild_idx_single = idx - t_s;                                        //映射到一张图上
    uint32_t rebuild_idx = batch_idx * pix_numb_single + rebuild_idx_single;        //映射到全局图上
    // 获得当前线程处理的像素点坐标
    float2 cur_pix = patch_grids[rebuild_idx];

    // if (idx == 16)
    //     printf("BBBBB %f %f %d %d %u\n", cur_pix.x, cur_pix.y, tile_id, cur_gs_id, rebuild_idx);

    int count_flag = 0;
    int x_index = 0;
    int y_index = 0;

    // tiles 的 X 坐标
    for (int ii = 0; ii < tx_numb; ii++)
    {
        float cur_st_x = ruler_x[ii];
        float cur_ed_x = ruler_x[ii + 1];
        if ((cur_pix.x >= cur_st_x) && (cur_pix.x < cur_ed_x))
        {
            x_index = ii;
            count_flag += 1;
        }
    }
    
    // tiles 的 Y 坐标
    for (int jj = 0; jj < ty_numb; jj++)
    {
        float cur_st_y = ruler_y[jj];
        float cur_ed_y = ruler_y[jj + 1];
        if ((cur_pix.y >= cur_st_y) && (cur_pix.y < cur_ed_y))
        {
            y_index = jj;
            count_flag += 1;
        }
    }

    if (count_flag == 2)
    {
        int tile_id = batch_idx * (tx_numb * ty_numb) + (y_index * tx_numb + x_index);

        for (int kk = 0; kk < max_numb; kk++)
        {
            int cur_gs_id = sorted_id_in_tiles[tile_id * max_numb + kk];
            int gs_in_pix_idx = rebuild_idx * max_numb + kk;
            gs_ids_in_pix[gs_in_pix_idx] = cur_gs_id;
            
            // if (idx == 16)
            //     printf("BBBBB %f %f %d %d %u\n", cur_pix.x, cur_pix.y, tile_id, cur_gs_id, rebuild_idx);

        }
    }
}  

// 合并tiles的的信息，吸收pad
__global__ void Cat_GS_for_Tiles(
    //输入数据
    const int max_numb,                 // 每个像素点分配的最大高斯点数量
    const int max_cat_numb,             // 合并周围pad后每个像素点分配的最大高斯数量
    const int tiles_numb,               // 一共包含的tiles数量
    const int pad_tiles_numb,           // 添加pad后一共包含的tiles数量
    const int tx_numb,                  // x方向tile数量
    const int ty_numb,                  // y方向tile数量
    const int numb_pad,                 // 指定的pad数量
    const int* gs_id_in_tiles,          // 每个tiles中的高斯ID，包含pad信息 [patch, pad_tiles_numb, max_numb]
    // 输出数据
    int* cat_id_in_tiles                // cat_id_in_tiles: [cur_patch, tiles_numb, max_numb*(2*pad_numb + 1)**2]
)
{
    auto patch_id = blockIdx.x;
    auto block = cg::this_thread_block();
    auto tile_id = block.thread_rank();
    if (tile_id >= tiles_numb) return;

    // 获得当前线程像素需要的周围高斯点信息
    int x_ori = tile_id % tx_numb;          // 恢复tiles的矩阵坐标
    int y_ori = tile_id / tx_numb;          // 恢复tiles的矩阵坐标
    int tx_pad = tx_numb + 2 * numb_pad;
    // 计数器
    int cur_cycle = 0;
    // 循环处理包括自己在内的邻域像素
    for (int dy = -numb_pad; dy <= numb_pad; dy++) {
        for (int dx = -numb_pad; dx <= numb_pad; dx++) {
            int x_new = x_ori + dx + numb_pad;
            int y_new = y_ori + dy + numb_pad;
            // 当前邻域tile, 循环过程包含了自己
            int tile_id_new = y_new * tx_pad + x_new;
            // 把当前tiles的数据合并进 cat_id_in_tiles
            for (int ii = 0; ii < max_numb; ii ++)
            {
                int related_id = gs_id_in_tiles[(patch_id * pad_tiles_numb + tile_id_new) * max_numb + ii];
                // 存入
                cat_id_in_tiles[(patch_id * tiles_numb + tile_id) * max_cat_numb + cur_cycle*max_numb + ii] = related_id;
            }
            // 切换到下一个tile
            cur_cycle += 1;
        }
    }

}