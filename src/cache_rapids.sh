#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
root="$XDG_CACHE_HOME/rapids-sources"
mkdir -p "$root"
fetch() {
    local name="$1" repo="$2" tag="$3" archive="$root/$1.tgz"
    mkdir -p "$root/$name"
    curl --retry 4 --retry-all-errors -fsSL "https://codeload.github.com/$repo/tar.gz/$tag" -o "$archive"
    tar -xzf "$archive" --strip-components=1 -C "$root/$name"
    echo "$name $repo $tag"
}
pids=()
while read -r package repo revision; do
    fetch "$package" "$repo" "$revision" &
    pids+=("$!")
done <<'PACKAGES'
CCCL NVIDIA/cccl v2.2.0
rmm rapidsai/rmm branch-24.02
cuco NVIDIA/cuCollections f823d30d6b08a60383266db25821074dbdbe5822
NvidiaCutlass NVIDIA/cutlass v2.10.0
fmt fmtlib/fmt 10.1.1
spdlog gabime/spdlog v1.12.0
PACKAGES
for pid in "${pids[@]}"; do wait "$pid"; done
touch runs/setup/rapids-archives.ok
