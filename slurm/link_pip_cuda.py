"""Make the pip CUDA wheels look like one toolkit: link runtime/cccl headers and libs next to nvcc."""
import glob
import os

import nvidia

base = list(nvidia.__path__)[0]
nvcc = os.path.join(base, "cuda_nvcc")
for pkg in ("cuda_runtime", "cuda_cccl"):
    for sub in ("include", "lib"):
        root = os.path.join(base, pkg, sub)
        for src in glob.glob(os.path.join(root, "**", "*"), recursive=True):
            if os.path.isdir(src):
                continue
            dst = os.path.join(nvcc, sub, os.path.relpath(src, root))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.lexists(dst):
                os.symlink(src, dst)
lib = os.path.join(nvcc, "lib")
if os.path.isdir(lib):
    for so in glob.glob(os.path.join(lib, "libcudart.so.*")):
        if not os.path.lexists(os.path.join(lib, "libcudart.so")):
            os.symlink(so, os.path.join(lib, "libcudart.so"))
    if not os.path.lexists(os.path.join(nvcc, "lib64")):
        os.symlink(lib, os.path.join(nvcc, "lib64"))
print("pip CUDA toolkit at", nvcc, "nvcc:", os.path.exists(os.path.join(nvcc, "bin", "nvcc")))
