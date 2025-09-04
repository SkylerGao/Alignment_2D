#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <cub/cub.cuh>
#include <inttypes.h> 

#include "cuda_config.h"
#include "init_memory.h"
#include "gs_operation.h"

// 处理高斯点：
// 生成每个高斯椭球的ID
// 生成每个高斯椭球的影响半径
// 线程数: 高斯点数量
__global__ void Process_GS(
    //输入数据
    const uint32_t total_gs_numb,     // 所有高斯点的数量
    float max_img_l,                  // 图像长宽中较长的一边
    const float3* in_conic,           // 当前高斯椭球的协方差
    //输出数据
    float3* gs_conic_inv,             // 当前高斯椭球的逆协方差
    float* gs_radii                   // 当前高斯椭球的影响半径
)
{
    // 获取当前线程的ID, 超过总像素数量就返回
    auto idx = cg::this_grid().thread_rank();
    if (idx >= total_gs_numb) return;
    
    // 计算当前高斯点的影响半径
    float3 cur_conic = in_conic[idx];
    float det = (cur_conic.x * cur_conic.z - cur_conic.y * cur_conic.y);   // 行列式计算公式
    // 行列式等于0，意味着当前这个GS球退化成了点，或者直线，已经不可用了，需要抛弃；
    if (det == 0.0f) return;
    // 这里面有一个二维矩阵矩阵逆矩阵的通用计算公式，跟元素和行列式相关
    // 协方差矩阵的逆矩阵依然对称，为了节省内存，依然只存储3个变量就行，对应矩阵元素的顺序是：
    // [0,0], [0, 1]([1, 0]), [1, 1]
    float det_inv = 1.f / det;
    float3 cur_conic_inv = {cur_conic.z * det_inv, -cur_conic.y * det_inv, cur_conic.x * det_inv};
    // 估算二维高斯在归一化图像平面上的覆盖范围，并生成一个最大半径；
    // 2D协方差矩阵的两个特征值表示2D椭圆的方差，开根号表示椭圆的两个半轴长度；
    // 计算二维协方差矩阵的特征值, 二维方阵协方差计算等价于解一元二次方程，有通用求根计算公式；
    // lambda1, lambda2 就是用求根公式解出来的两个特征值
    float mid = 0.5f * (cur_conic.x + cur_conic.z);
    // max(0.1f, mid * mid - det) 防止数值不稳定
    float lambda1 = mid + sqrt(max(0.1f, mid * mid - det)); // 计算一元二次方程根的公式
    float lambda2 = mid - sqrt(max(0.1f, mid * mid - det)); // 计算一元二次方程根的公式
    // 用3倍长轴距离，控制影响像素的范围
    float cur_radius = 3.f * sqrt(max(lambda1, lambda2));
    // 保存数据
    gs_conic_inv[idx] = {cur_conic_inv.x, cur_conic_inv.y, cur_conic_inv.z};
    gs_radii[idx] = cur_radius / max_img_l;
    // gs_radii[idx] = cur_radius;
    // if (idx == 0) printf("BB %f\n", gs_radii[idx]);
}

// // 处理高斯数据：计算每个像素由哪些高斯点影响
// // 线程数: 像素数量
// __global__ void Get_GS_ID_for_Render_CUDA(
//     // 输入数据
//     const uint32_t batch_pix_numb,      // 输入点云的数量
//     const uint32_t numb_gs,             // 所有高斯点的数量
//     const uint32_t* gs_ids,             // 所有高斯点的索引
//     const float2* gs_xy_all,            // 所有2D高斯椭球的中心位置
//     const float2* pc_xy,                 // patches 里面当前的像素坐标
//     const float* gs_radii,              // 2D高斯椭球的影响半径
//     // 输出数据
//     uint32_t* pix_gs_ids                // 每个高斯点渲染时候需要使用的高斯球ID索引
// )
// {
//     // 获取当前线程的ID
//     auto idx = cg::this_grid().thread_rank();
//     auto block = cg::this_thread_block();
//     auto idx_in_block = block.thread_rank();

//     // 按 block 初始化共享缓存 16*16*12 = 3072 byte = 3K 很安全
//     __shared__ float2   collected_xy_gs[BLOCK_SIZE];      // 每个元素 8 字节（float2），高斯椭球的中心坐标
//     __shared__ float    collected_rd_gs[BLOCK_SIZE];      // 每个元素 4 字节（float），高斯椭球的半径数据
//     __shared__ uint32_t collected_id_gs[BLOCK_SIZE];      // 每个元素 4 字节（uint32_t），高斯椭球的索引ID
    
//     // 总共需要计算的距离数量
//     uint32_t todo = numb_gs;
//     // 总共需要迭代的轮数
//     const uint32_t rounds = ((todo + BLOCK_SIZE - 1) / BLOCK_SIZE);
//     // 临时缓存的影响当前像素渲染的高斯椭圆ID列表，初始化数值大于总高斯球数量，用于筛选
//     uint32_t gs_id_list[GS_BUFFER];
//     for (int i = 0; i < GS_BUFFER; i++) gs_id_list[i] = numb_gs + 10;
//     // 临时缓存的影响当前像素渲染的高斯椭圆距离列表
//     float gs_dist[GS_BUFFER];
//     for (int i = 0; i < GS_BUFFER; i++) gs_dist[i] = 100.;
//     // 当前线程处理的像素
//     float2 cur_patch_xy;
//     if (idx >= batch_pix_numb) 
//         // 初始化一个超大数值，无用数据
//         cur_patch_xy = float2 {1000, 1000};
//     else 
//         cur_patch_xy = pc_xy[idx];

//     // if (idx == 0)
//     // {
//     //     for (uint32_t i = 0; i < BLOCK_SIZE; i++)
//     //     {
//     //         printf("CCCCCAAAAA  GS_ID %u GS_XY %f %f RADII %f CYC %u\n", gs_ids[i], gs_xy_all[i].x, gs_xy_all[i].y, gs_radii[i], i);
//     //     }
//     //     printf("\n ############################## \n");
//     // }

//     // 循环计算
//     for (uint32_t i = 0; i < rounds; i++, todo -= (BLOCK_SIZE))
//     {
//         // 当前线程应该搬运哪个索引的高斯数据
//         uint32_t gs_idx_cur_round = i * (BLOCK_SIZE) + idx_in_block;
//         // printf("gs_idx_cur_round %u \n", gs_idx_cur_round);

//         // 存入共享缓存
//         if (gs_idx_cur_round < numb_gs)
//         {
//             collected_xy_gs[idx_in_block] = gs_xy_all[gs_idx_cur_round];
//             collected_rd_gs[idx_in_block] = gs_radii[gs_idx_cur_round];
//             collected_id_gs[idx_in_block] = gs_ids[gs_idx_cur_round];
//             // if (gs_ids[gs_idx_cur_round] == 20395)
//             // printf("\n X %f Y %f %f %u \n", gs_xy_all[gs_idx_cur_round].x,  gs_xy_all[gs_idx_cur_round].y, 
//             //                                 gs_radii[gs_idx_cur_round], gs_ids[idx_in_block]);
//         }
//         else
//         {
//             collected_xy_gs[idx_in_block] = float2 {1000., 1000.};
//             collected_rd_gs[idx_in_block] = 100.;
//             collected_id_gs[idx_in_block] = 5000000;
//         }
        
//         // if (idx == 0)
//         // {
//         //     for (uint32_t i = 0; i < BLOCK_SIZE; i++)
//         //         printf("SSSSSAAAAA  GS_ID %u GS_XY %f %f RADII %f \n", collected_id_gs[i], collected_xy_gs[i].x, collected_xy_gs[i].y, collected_rd_gs[i]);
//         //     printf("\n ############################## \n");
//         // }
        
//         block.sync();

//         // for循环开始计算相对每个高斯点的距离
//         for (int j = 0; j < min(BLOCK_SIZE, todo); j++)
//         {
//             // 计算当前像线程素距离当前循环高斯点的欧式距离
//             float2 gs_xy = collected_xy_gs[j];
//             float cur_radii = collected_rd_gs[j];
//             uint32_t cur_gs_id = collected_id_gs[j];
            
//             // if (idx == 0)
//             // {
//             //     printf("TTTTTAAAAA  GS_ID %u GS_XY %f %f RADII %f IDX %u\n", cur_gs_id, gs_xy.x, gs_xy.y, cur_radii, j);
//             //     // printf("IDX %u BLOCK_SIZE %u todo %u \n", j, BLOCK_SIZE, todo);
//             // }
         
//             // 两点间距离
//             float cur_dist = sqrtf((cur_patch_xy.x - gs_xy.x)*(cur_patch_xy.x - gs_xy.x) + (cur_patch_xy.y - gs_xy.y)*(cur_patch_xy.y - gs_xy.y));
//             // printf("CUR ROUND %d CUR DIST %f CUR PX PY %f %f CUR GX GY %f %f\n", j, cur_dist, cur_patch_xy.x, cur_patch_xy.y, gs_xy.x, gs_xy.y);

//             // 如果距离小于影响半径，意味着当前像素渲染需要这个高斯点
//             if (cur_dist <= cur_radii)
//             {
//                 // printf("\n像素正确 HHHHHHHH %f %f \n", cur_patch_xy.x, cur_patch_xy.y);
//                 // printf("\n高斯正确 NNNNNNNN X %f Y %f \n", gs_xy.x, gs_xy.y);
//                 // printf("\nMMMMMMMM %f %f %u\n", cur_dist, cur_radii, cur_gs_id);

//                 uint32_t insert_pos = GS_BUFFER;
//                 // 找到需要插入的位置 
//                 for (uint32_t k = 0; k < GS_BUFFER; k++)
//                 {
//                     if (cur_dist < gs_dist[k])
//                     {
//                         insert_pos = k;
//                         break;
//                     }
//                 }
//                 // printf("INSERT POS %u \n", insert_pos);

//                 // 插入数据
//                 if (insert_pos < GS_BUFFER)
//                 {
//                     // 将 insert_pos 后的元素向后移动一格
//                     for (uint32_t k = GS_BUFFER - 1; k > insert_pos; k--) {
//                         gs_dist[k] = gs_dist[k - 1];
//                         gs_id_list[k]  = gs_id_list[k - 1];
//                     }
//                     // 插入新的元素
//                     gs_dist[insert_pos] = cur_dist;
//                     gs_id_list[insert_pos]  = cur_gs_id;                    
//                 }
//             }
//         }
//         // 注意，一定要等待批次完成计算后再进行下次循环；
//         // 否则共享内存会被先计算完毕的轮次进行修改
//         block.sync();
//     }
    
//     // 和所有的高斯点计算完毕后，将数据保存到输出显存中，只需要保存ID
//     if (idx < batch_pix_numb)
//     {
//         for (uint32_t i = 0; i < GS_BUFFER; i++)
//             pix_gs_ids[GS_BUFFER * idx + i] = gs_id_list[i];
//     }
// }


// 处理高斯数据：计算每个像素由哪些高斯点影响
// 线程数: 像素数量
__global__ void Get_GS_ID_for_Render_CUDA(
    // 输入数据
    const uint32_t batch_pix_numb,      // 输入点云的数量
    const uint32_t numb_gs,             // 所有高斯点的数量
    const uint32_t* gs_ids,             // 所有高斯点的索引
    const float2* gs_xy_all,            // 所有2D高斯椭球的中心位置
    const float2* pc_xy,                 // patches 里面当前的像素坐标
    const float* gs_radii,              // 2D高斯椭球的影响半径
    // 输出数据
    uint32_t* pix_gs_ids                // 每个高斯点渲染时候需要使用的高斯球ID索引
)
{
    // 获取当前线程的ID
    auto idx = cg::this_grid().thread_rank();
    auto block = cg::this_thread_block();
    auto idx_in_block = block.thread_rank();

    // 按 block 初始化共享缓存 16*16*12 = 3072 byte = 3K 很安全
    __shared__ float2   collected_xy_gs[BLOCK_SIZE];      // 每个元素 8 字节（float2），高斯椭球的中心坐标
    __shared__ float    collected_rd_gs[BLOCK_SIZE];      // 每个元素 4 字节（float），高斯椭球的半径数据
    __shared__ uint32_t collected_id_gs[BLOCK_SIZE];      // 每个元素 4 字节（uint32_t），高斯椭球的索引ID
    
    // 总共需要计算的距离数量
    uint32_t todo = numb_gs;
    // 总共需要迭代的轮数
    const uint32_t rounds = ((todo + BLOCK_SIZE - 1) / BLOCK_SIZE);
    // 临时缓存的影响当前像素渲染的高斯椭圆ID列表，初始化数值大于总高斯球数量，用于筛选
    uint32_t gs_id_list[GS_BUFFER];
    for (int i = 0; i < GS_BUFFER; i++) gs_id_list[i] = numb_gs + 10;
    // 临时缓存的影响当前像素渲染的高斯椭圆距离列表
    float gs_dist[GS_BUFFER];
    for (int i = 0; i < GS_BUFFER; i++) gs_dist[i] = 100.;
    // 当前线程处理的像素
    float2 cur_patch_xy;
    if (idx >= batch_pix_numb) 
        // 初始化一个超大数值，无用数据
        cur_patch_xy = float2 {1000, 1000};
    else 
        cur_patch_xy = pc_xy[idx];

    // if (idx == 0)
    // {
    //     for (uint32_t i = 0; i < BLOCK_SIZE; i++)
    //     {
    //         printf("CCCCCAAAAA  GS_ID %u GS_XY %f %f RADII %f CYC %u\n", gs_ids[i], gs_xy_all[i].x, gs_xy_all[i].y, gs_radii[i], i);
    //     }
    //     printf("\n ############################## \n");
    // }

    // 循环计算
    for (uint32_t i = 0; i < rounds; i++, todo -= (BLOCK_SIZE))
    {
        // 当前线程应该搬运哪个索引的高斯数据
        uint32_t gs_idx_cur_round = i * (BLOCK_SIZE) + idx_in_block;
        // printf("gs_idx_cur_round %u \n", gs_idx_cur_round);

        // 存入共享缓存
        if (gs_idx_cur_round < numb_gs)
        {
            collected_xy_gs[idx_in_block] = gs_xy_all[gs_idx_cur_round];
            collected_rd_gs[idx_in_block] = gs_radii[gs_idx_cur_round];
            collected_id_gs[idx_in_block] = gs_ids[gs_idx_cur_round];
            // if (gs_ids[gs_idx_cur_round] == 20395)
            // printf("\n X %f Y %f %f %u \n", gs_xy_all[gs_idx_cur_round].x,  gs_xy_all[gs_idx_cur_round].y, 
            //                                 gs_radii[gs_idx_cur_round], gs_ids[idx_in_block]);
        }
        else
        {
            collected_xy_gs[idx_in_block] = float2 {1000., 1000.};
            collected_rd_gs[idx_in_block] = 100.;
            collected_id_gs[idx_in_block] = 5000000;
        }
        
        // if (idx == 0)
        // {
        //     for (uint32_t i = 0; i < BLOCK_SIZE; i++)
        //         printf("SSSSSAAAAA  GS_ID %u GS_XY %f %f RADII %f \n", collected_id_gs[i], collected_xy_gs[i].x, collected_xy_gs[i].y, collected_rd_gs[i]);
        //     printf("\n ############################## \n");
        // }
        
        block.sync();

        // for循环开始计算相对每个高斯点的距离
        for (int j = 0; j < min(BLOCK_SIZE, todo); j++)
        {
            // 计算当前像线程素距离当前循环高斯点的欧式距离
            float2 gs_xy = collected_xy_gs[j];
            float cur_radii = collected_rd_gs[j];
            uint32_t cur_gs_id = collected_id_gs[j];
            
            // if (idx == 0)
            // {
            //     printf("TTTTTAAAAA  GS_ID %u GS_XY %f %f RADII %f IDX %u\n", cur_gs_id, gs_xy.x, gs_xy.y, cur_radii, j);
            //     // printf("IDX %u BLOCK_SIZE %u todo %u \n", j, BLOCK_SIZE, todo);
            // }
         
            // 两点间距离
            float cur_dist = sqrtf((cur_patch_xy.x - gs_xy.x)*(cur_patch_xy.x - gs_xy.x) + (cur_patch_xy.y - gs_xy.y)*(cur_patch_xy.y - gs_xy.y));
            // printf("CUR ROUND %d CUR DIST %f CUR PX PY %f %f CUR GX GY %f %f\n", j, cur_dist, cur_patch_xy.x, cur_patch_xy.y, gs_xy.x, gs_xy.y);

            // 如果距离小于影响半径，意味着当前像素渲染需要这个高斯点
            if (cur_dist <= cur_radii)
            {
                // printf("\n像素正确 HHHHHHHH %f %f \n", cur_patch_xy.x, cur_patch_xy.y);
                // printf("\n高斯正确 NNNNNNNN X %f Y %f \n", gs_xy.x, gs_xy.y);
                // printf("\nMMMMMMMM %f %f %u\n", cur_dist, cur_radii, cur_gs_id);

                uint32_t insert_pos = GS_BUFFER;
                // 找到需要插入的位置 
                for (uint32_t k = 0; k < GS_BUFFER; k++)
                {
                    if (cur_dist < gs_dist[k])
                    {
                        insert_pos = k;
                        break;
                    }
                }
                // printf("INSERT POS %u \n", insert_pos);

                // 插入数据
                if (insert_pos < GS_BUFFER)
                {
                    // 将 insert_pos 后的元素向后移动一格
                    for (uint32_t k = GS_BUFFER - 1; k > insert_pos; k--) {
                        gs_dist[k] = gs_dist[k - 1];
                        gs_id_list[k]  = gs_id_list[k - 1];
                    }
                    // 插入新的元素
                    gs_dist[insert_pos] = cur_dist;
                    gs_id_list[insert_pos]  = cur_gs_id;                    
                }
            }
        }
        // 注意，一定要等待批次完成计算后再进行下次循环；
        // 否则共享内存会被先计算完毕的轮次进行修改
        block.sync();
    }
    
    // 和所有的高斯点计算完毕后，将数据保存到输出显存中，只需要保存ID
    if (idx < batch_pix_numb)
    {
        for (uint32_t i = 0; i < GS_BUFFER; i++)
            pix_gs_ids[GS_BUFFER * idx + i] = gs_id_list[i];
    }
}
