#!/usr/bin/env bash
set -euxo pipefail
source configs/env.sh
export PATH="$AISYS_ROOT/.venv/bin:$AISYS_ROOT/.venv-quest/bin:$PATH"
until [[ -f runs/setup/build-tools.ok && -f runs/setup/quest-archives.ok && -f runs/setup/rapids-archives.ok ]]; do sleep 5; done
upstream="$AISYS_ROOT/third_party/Quest"
quest="$AISYS_ROOT/third_party/Quest-build"
archive="$AISYS_ROOT/.cache/quest-sources"
python_dev="$AISYS_ROOT/.cache/python-dev"
mkdir -p "$quest"
git -C "$upstream" archive HEAD | tar -xf - -C "$quest"
for pair in flashinfer:flashinfer pybind:pybind11 raft:raft; do
    dest="$quest/kernels/3rdparty/${pair%%:*}"
    if [[ -d "$dest" && ! -L "$dest" ]]; then rmdir "$dest"; fi
    ln -sfnT "$archive/${pair#*:}" "$dest"
done
# Remove the old host compiler requirement. RAFT's inline selector is used without building unused libraries.
sed -i '/^set(CMAKE_C_COMPILER /d; /^set(CMAKE_CXX_COMPILER /d' "$quest/quest/ops/CMakeLists.txt"
sed -i 's/COMPILE_LIBRARY          ON/COMPILE_LIBRARY          OFF/' "$quest/quest/ops/cmake/get_raft.cmake"
for change in CMakeLists.txt cmake/get_raft.cmake; do
    diff -u "$upstream/quest/ops/$change" "$quest/quest/ops/$change" || [[ $? -eq 1 ]]
done >runs/setup/quest-build.patch
rapids="$XDG_CACHE_HOME/rapids-sources"
patches="$quest/quest/ops/build/_deps/rapids-cmake-src/rapids-cmake/cpm/patches"
for package in CCCL cuco spdlog; do
    patch_dir="$package"
    [[ "$package" != CCCL ]] || patch_dir=cccl
    for change in "$patches/$patch_dir/"*.diff; do
        if patch -d "$rapids/$package" -p1 --dry-run --forward <"$change" >/dev/null; then
            patch -d "$rapids/$package" -p1 --forward <"$change"
        fi
    done
done
args=(
    -DRAFT_NVTX=OFF -DRAFT_COMPILE_LIBRARY=OFF -DBUILD_TESTS=OFF
    -DBUILD_PRIMS_BENCH=OFF -DBUILD_ANN_BENCH=OFF
    -DCPM_CCCL_SOURCE="$rapids/CCCL"
    -DCPM_rmm_SOURCE="$rapids/rmm"
    -DCPM_cuco_SOURCE="$rapids/cuco"
    -DCPM_NvidiaCutlass_SOURCE="$rapids/NvidiaCutlass"
    -DCPM_fmt_SOURCE="$rapids/fmt"
    -DCPM_spdlog_SOURCE="$rapids/spdlog"
    -S "$quest/quest/ops" -B "$quest/quest/ops/build-local" -G Ninja
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
    -DPython_EXECUTABLE="$AISYS_ROOT/.venv/bin/python"
    -DPython_INCLUDE_DIR="$python_dev/usr/include/python3.12"
    -DPython_LIBRARY=/usr/lib/x86_64-linux-gnu/libpython3.12.so.1.0
    "-DCMAKE_CXX_FLAGS=-I$python_dev/usr/include"
    "-DCMAKE_CUDA_FLAGS=-I$python_dev/usr/include"
    -DCPM_raft_SOURCE="$archive/raft"
    -Drapids-cmake-url=https://codeload.github.com/rapidsai/rapids-cmake/zip/refs/heads/branch-24.02
)
if [[ ! -f runs/setup/venv.ok ]]; then
    /usr/bin/cmake "${args[@]}" >runs/setup/quest-configure-early.log 2>&1 || true
fi
until [[ -f runs/setup/venv.ok ]]; do sleep 5; done
python -c 'import torch; x=torch.ones(8,device="cuda",dtype=torch.bfloat16); assert (x+x).sum().item()==16; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),torch.cuda.get_device_capability())'
prefix=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')
/usr/bin/cmake "${args[@]}" -DCMAKE_PREFIX_PATH="$prefix"
/usr/bin/cmake --build "$quest/quest/ops/build-local" --parallel 3
for extension in "$quest"/quest/ops/build-local/_kernels*.so; do
    ln -sfn "$extension" "$quest/quest/"
done
export PYTHONPATH="$quest"
python -c 'import torch; import quest.utils; print(quest.utils._kernels.__file__)'
touch runs/setup/quest-build.ok
python -u src/check_quest.py
touch runs/setup/quest-build.checked
