#include <stdio.h>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <torch/torch.h>
// 包含下面需要链接函数的头文件
#include "python_port.h"

// Python 绑定接口
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("gen_anchors_for_patches", &gen_anchors_for_patches);
}
