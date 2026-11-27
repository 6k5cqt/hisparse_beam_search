#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
root="$AISYS_ROOT/.cache/quest-sources"
mkdir -p "$root"
fetch() {
    local owner="$1" repo="$2" rev="$3" dest="$root/$2"
    mkdir -p "$dest"
    curl --retry 4 --retry-all-errors -fsSL \
        "https://codeload.github.com/$owner/$repo/tar.gz/$rev" -o "$root/$repo.tgz"
    tar -xzf "$root/$repo.tgz" --strip-components=1 -C "$dest"
    printf '%s %s\n' "$repo" "$rev"
}
fetch flashinfer-ai flashinfer 9f49803b1db0a40ea0019ad98b8bb5d4f1593c77 &
flashinfer=$!
fetch pybind pybind11 768cebe17e65c2a0a64ed067510729efc3c7ff6c &
pybind=$!
fetch rapidsai raft 1e4961e2354afba116e3479c5ec9041937b9922e &
raft=$!
wait "$flashinfer"
wait "$pybind"
wait "$raft"
touch runs/setup/quest-archives.ok
