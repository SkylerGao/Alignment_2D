#include <cub/cub.cuh>
#include <inttypes.h> 

#include "cuda_config.h"
#include "gs_operation.h"

// 处理高斯点, 计算每个高斯点的分类
__global__ void Process_GS_Classify(
    // 输入数据
    const int numb_gs,            // 所有高斯点的数量
    const int patch_numb,         // 所有Patch的数量
    const int tiles_nx,           // tiles水平方向的数量
    const int tiles_ny,           // tiles垂直方向的数量
    const float* tiles_x,         // tiles的水平中心坐标
    const float* tiles_y,         // tiles的垂直中心坐标
    const float2* gs_pos,         // 所有高斯点的位置
    //输出数据
    bool* gs_touched_patches,     // tensor尺寸[gs_numb, patch_numb]
    float* gs_in_tiles_x,         // tensor尺寸[gs_numb, patch_numb]
    float* gs_in_tiles_y          // tensor尺寸[gs_numb, patch_numb]
)
{
    // 获取当前线程的ID, 超过总像素数量就返回
    auto idx = cg::this_grid().thread_rank();
    if (idx >= numb_gs) return;

    // 循环盘点当前高斯点的情况
    for (int ii = 0; ii < patch_numb; ii++)
    {   // 拿到当前线程的高斯点
        float2 cur_batch_gs = gs_pos[ii*numb_gs + idx];    
        int count_flag = 0;
        // tiles 的 X 坐标
        for (int jj = 0; jj < tiles_nx; jj++)
        {
            float cur_st_x = tiles_x[jj];
            float cur_ed_x = tiles_x[jj + 1];
            if ((cur_batch_gs.x >= cur_st_x) && (cur_batch_gs.x < cur_ed_x))
            {
                gs_in_tiles_x[idx*patch_numb + ii] = jj;
                count_flag += 1;
            }
        }
        // tiles 的 Y 坐标
        for (int kk = 0; kk < tiles_ny; kk++)
        {
            float cur_st_y = tiles_y[kk];
            float cur_ed_y = tiles_y[kk + 1];
            if ((cur_batch_gs.y >= cur_st_y) && (cur_batch_gs.y < cur_ed_y))
            {
                gs_in_tiles_y[idx*patch_numb + ii] = kk;
                count_flag += 1;
            }
        }
        if (count_flag == 2)
        {
            gs_touched_patches[idx*patch_numb + ii] = true;
            // printf("%d \n", ii);
        }
    }
}

// // 处理高斯数据：计算每个像素由哪些高斯点影响
// // 线程数: 像素数量
// __global__ void Get_GS_ID_for_Render_CUDA(
//     // 输入数据
//     const int pix_numb_single,          // 单张图片像素数量
//     const int numb_gs,                  // 所有高斯点的数量
//     const uint32_t* block_s,            // 渲染图片的起始 Block ID
//     const uint32_t* block_e,            // 渲染图片的终点 Block ID
//     const uint32_t* thread_s,           // 渲染图片的起始 Thread ID
//     const uint32_t* thread_e,           // 渲染图片的终点 Thread ID
//     const int* gs_ids,                  // 所有高斯点的索引
//     const float2* gs_xy_all,            // 所有2D高斯椭球的中心位置
//     const float2* pc_xy,                // patches 里面当前的像素坐标
//     const float* gs_radii,              // 2D高斯椭球的影响半径
//     // 输出数据
//     int* pix_gs_ids                     // 每个高斯点渲染时候需要使用的高斯球ID索引
// )
// {
//     // 获取当前线程在 grids 阵列中的Z位置，决定当前处理哪个 batch 的数据
//     uint32_t cur_img_batch = blockIdx.z;
//     // 获取当前线程所在block的id
//     uint32_t cur_block_id = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
//     // 如果当前的 block ID 不在范围内，说明当前Block不参与计算, 退出就行
//     uint32_t b_s = block_s[cur_img_batch];
//     uint32_t b_e = block_e[cur_img_batch];

//     // printf("\n b_s b_e %u %u \n", b_s, b_e);

//     // 注意，这里必须有等于 cur_block_id >= b_e，因为是左闭右开区间
//     if ((cur_block_id < b_s)||(cur_block_id >= b_e)) return;
    
//     // 获取当前线程所在的block对象
//     auto block = cg::this_thread_block();
//     // 获取当前线程在对应block的ID
//     auto idx_in_block = block.thread_rank();
//     // 获取当前线程的ID
//     auto idx = cg::this_grid().thread_rank();
    
//     // printf("cur_idx %u \n", idx);

//     // 按 block 初始化共享缓存 16*16*12 = 3072 byte = 3K 很安全
//     __shared__ float2   collected_xy_gs[BLOCK_SIZE];      // 每个元素 8 字节（float2），高斯椭球的中心坐标
//     __shared__ float    collected_rd_gs[BLOCK_SIZE];      // 每个元素 4 字节（float），高斯椭球的半径数据
//     __shared__ uint32_t collected_id_gs[BLOCK_SIZE];      // 每个元素 4 字节（uint32_t），高斯椭球的索引ID

//     // 总共需要计算的距离数量
//     int todo = numb_gs;
//     // 总共需要迭代的轮数
//     const int rounds = ((todo + BLOCK_SIZE - 1) / BLOCK_SIZE);
//     // 临时缓存的影响当前像素渲染的高斯椭圆ID列表，初始化数值大于总高斯球数量，用于筛选
//     int gs_id_list[GS_BUFFER];
//     for (int i = 0; i < GS_BUFFER; i++) gs_id_list[i] = numb_gs + 10;
//     // 临时缓存的影响当前像素渲染的高斯椭圆距离列表
//     float gs_dist[GS_BUFFER];
//     for (int i = 0; i < GS_BUFFER; i++) gs_dist[i] = 100.;
    
//     // 计算当前线程映射回保存像素内存的连续空间的索引
//     // 注意，这里包含额外的线程信息 (未整除的Block内，额外线程)
//     int rebuild_idx_single = idx - thread_s[cur_img_batch];            //映射到一张图上
//     int rebuild_idx = cur_img_batch * pix_numb_single + rebuild_idx_single;   //映射到全局图上
//     // 连续内存取当前线程处理的像素
//     float2 cur_pix_xy = pc_xy[rebuild_idx];

//     // if (idx == 100)
//     //     printf("cur_pix_xy 100 pix_xy %f %f\n", cur_pix_xy.x, cur_pix_xy.y);

//     // 循环计算
//     for (int i = 0; i < rounds; i++, todo -= (BLOCK_SIZE))
//     {
//         // 当前线程应该搬运哪个索引的高斯数据
//         int gs_idx_cur_round = i * (BLOCK_SIZE) + idx_in_block;
//         // printf("gs_idx_cur_round %u \n", gs_idx_cur_round);

//         // 搬运数据，存入共享缓存，block内不管对错线程都需要搬运
//         if (gs_idx_cur_round < numb_gs)
//         {
//             collected_xy_gs[idx_in_block] = gs_xy_all[gs_idx_cur_round];
//             collected_rd_gs[idx_in_block] = gs_radii[gs_idx_cur_round];
//             collected_id_gs[idx_in_block] = gs_ids[gs_idx_cur_round];
//         }
        
//         block.sync();

//         // 判定哪些ID是错的，不用计算，直接 return
//         // if (rebuild_idx_single > pix_numb_single) return;

//         // for 循环开始计算相对每个高斯点的距离，有todo可以屏蔽后block内无效像素
//         for (int j = 0; j < min(BLOCK_SIZE, todo); j++)
//         {
//             // 计算当前像线程素距离当前循环高斯点的欧式距离
//             float2 gs_xy = collected_xy_gs[j];
//             float cur_radii = collected_rd_gs[j];
//             uint32_t cur_gs_id = collected_id_gs[j];

//             // if (idx == 100)
//             // {
//             //     printf("TTT GS_ID %u GS_XY %f %f RADII %f IDX %u\n", cur_gs_id, gs_xy.x, gs_xy.y, cur_radii, j);
//             //     printf("IDX %u BLOCK_SIZE %u todo %u \n", j, BLOCK_SIZE, todo);
//             // }

//             // 两点间距离的平方
//             float cur_dist = (cur_pix_xy.x - gs_xy.x)*(cur_pix_xy.x - gs_xy.x) + (cur_pix_xy.y - gs_xy.y)*(cur_pix_xy.y - gs_xy.y);
//             // printf("CUR ROUND %d CUR DIST %f CUR PX PY %f %f CUR GX GY %f %f\n", j, cur_dist, cur_patch_xy.x, cur_patch_xy.y, gs_xy.x, gs_xy.y);

//             // 如果距离小于影响半径，意味着当前像素渲染需要这个高斯点
//             if (cur_dist <= (cur_radii * cur_radii))
//             {
//                 // printf("\n像素正确 HHHHHHHH %f %f \n", cur_patch_xy.x, cur_patch_xy.y);
//                 // printf("\n高斯正确 NNNNNNNN X %f Y %f \n", gs_xy.x, gs_xy.y);
//                 // printf("\nMMMMMMMM %f %f %u\n", cur_dist, cur_radii, cur_gs_id);

//                 int insert_pos = GS_BUFFER;
//                 // 找到需要插入的位置 
//                 for (int k = 0; k < GS_BUFFER; k++)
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
//                     for (int k = GS_BUFFER - 1; k > insert_pos; k--) {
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
    
//     // if (idx == 100)
//     // {
//     //     for (uint32_t i = 0; i < GS_BUFFER; i++)
//     //         printf("DIST 100 gs_id %u\n", gs_id_list[i]);
//     // }
        
//     // 和所有的高斯点计算完毕后，将数据保存到输出显存中，只需要保存ID
//     int base_idx = cur_img_batch * (pix_numb_single * GS_BUFFER) + rebuild_idx_single * GS_BUFFER;
//     for (int i = 0; i < GS_BUFFER; i++)
//         pix_gs_ids[base_idx + i] = gs_id_list[i];

// }
