"""Build the pinned upstream HiSparse CUDA kernels with local PyTorch bindings."""
import re
from pathlib import Path

from torch.utils.cpp_extension import load

upstream = Path("third_party/vllm-baseline/csrc")
build = Path(".cache/torch_extensions/aisys_hisparse_probe").resolve()
build.mkdir(parents=True, exist_ok=True)
source = (upstream / "hisparse_kernels.cu").read_text()
source = source.replace('#include "torch_utils.h"\n#include "ops.h"', """#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/library.h>""")
source = re.sub(r"#include <torch/(?:csrc/stable|headeronly)/.*>\n", "", source)
source = (source.replace("torch::stable::Tensor", "at::Tensor")
                .replace("torch::stable::accelerator::DeviceGuard", "c10::cuda::CUDAGuard")
                .replace("torch::headeronly::ScalarType", "at::ScalarType")
                .replace("STD_TORCH_CHECK", "TORCH_CHECK")
                .replace(".get_device_index()", ".get_device()")
                .replace("get_current_cuda_stream()", "c10::cuda::getCurrentCUDAStream().stream()"))
bindings = (upstream / "torch_bindings.cpp").read_text()
operators = ("hisparse_resolve_residency", "hisparse_gather_compact")
for op in operators:
    schema = re.search(r'ops.def\(\s*"' + op + r'\(.*?-> \(\)"\);', bindings, re.S)
    assert schema is not None
    source += f"\nTORCH_LIBRARY_FRAGMENT(aisys_hisparse, ops) {{ {schema[0]} }}\n"
    source += f'TORCH_LIBRARY_IMPL(aisys_hisparse, CUDA, ops) {{ ops.impl("{op}", &{op}); }}\n'
file = build / "upstream_probe.cu"
file.write_text(source)
library = load("aisys_hisparse_probe", [str(file)], build_directory=str(build),
               extra_cuda_cflags=["-O3"], is_python_module=False, verbose=True)
Path("runs/baseline/hisparse-probe.path").write_text(str(library) + "\n")
