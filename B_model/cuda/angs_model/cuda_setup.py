import os

from torch.utils.cpp_extension import load

# 编译A100和4090平台
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0 8.9"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

# 配置路径为相对路径, 这样方便迁移
# 获取当前.py文件的路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 编译生成文件的输出路径
COMPILE_DIR=os.path.join(BASE_DIR, "cuda_compile")
os.makedirs(COMPILE_DIR, exist_ok=True)

ANGS_cuda_tools = load(
    name="ANGS_cuda_tools",
    sources=[os.path.join(BASE_DIR, "extension.cpp"),
              os.path.join(BASE_DIR, "init_memory.cu"),
             os.path.join(BASE_DIR, "gs_operation.cu"),
              os.path.join(BASE_DIR, "render.cu"),
             #  os.path.join(BASE_DIR, "ssim.cu"),
             os.path.join(BASE_DIR, "python_port.cu")],  # 替换为你的实际源文件名
    
    extra_cflags=["-std=c++17",
                  "-DCUDA_VERSION=12060"],
    # 可选优化项
    extra_cuda_cflags=["-std=c++17", 
                       "-lineinfo", 
                       "-use_fast_math",
                    #    "-gencode=arch=compute_80,code=sm_86",
                       "--expt-relaxed-constexpr",
                        # 指定CUDA版本是12.6
                       "-DCUDA_VERSION=12060"],  

    extra_include_paths=["/home/gaoyu/GaoYu_lib/glm-1.0.2",
                         "/home/gaoyu/anaconda3/envs/torch26/lib/python3.12/site-packages/torch/include",
                         "/home/gaoyu/anaconda3/envs/torch26/lib/python3.12/site-packages/torch/include/torch/csrc/api/include"],
    
    verbose=True,
    
    build_directory=COMPILE_DIR
)