#include <stdio.h>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <torch/torch.h>
// 包含下面需要链接函数的头文件
#include "python_port.h"

// Python 绑定接口
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("gaussian_classification", &gaussian_classification_CUDA);
    m.def("init_GPU_grids_and_blocks", &init_GPU_grids_and_blocks_CUDA);
    m.def("clip_GPU_for_workers", &clip_GPU_for_workers_CUDA);
    m.def("init_GPU_memory_fw", &init_GPU_memory_fw_CUDA);
    m.def("init_GPU_memory_bw", &init_GPU_memory_bw_CUDA);
    m.def("process_gs_for_radii", &process_gs_for_radii_CUDA);
    m.def("gaussian_statistic_numb_for_tiles", &gaussian_statistic_numb_for_tiles_CUDA);
    m.def("gaussian_statistic_id_for_tiles", &gaussian_statistic_id_for_tiles_CUDA);
    m.def("gaussian_statistic_dist_and_ids_for_pixels", &gaussian_statistic_dist_and_ids_for_pixels_CUDA);
    m.def("gaussian_statistic_dist_and_ids_for_tiles", &gaussian_statistic_dist_and_ids_for_tiles_CUDA);
    m.def("broadcast_id_to_pixels", &broadcast_id_to_pixels_CUDA);
    m.def("gaussian_cat_id_for_tiles", &gaussian_cat_id_for_tiles_CUDA);
    m.def("render_images_fw", &render_images_fw_CUDA);
    m.def("render_images_bw", &render_images_bw_CUDA);
}
