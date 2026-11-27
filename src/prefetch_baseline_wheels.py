"""Resume parallel downloads of large pinned CUDA wheels from official PyPI."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from time import sleep

import requests
from urllib3.exceptions import HTTPError

root = Path(".cache/vllm-wheels")
root.mkdir(exist_ok=True)
packages = {"torch": "2.14.0", "vllm": "0.34.0"}


def fetch_chunk(file, start, stop):
    dest = root / f"{file['filename']}.{start}.chunk"
    size = stop - start + 1
    if dest.exists() and dest.stat().st_size == size:
        return dest
    stage = dest.with_suffix(".part")
    for attempt in range(7):
        try:
            if stage.exists() and stage.stat().st_size > size:
                stage.unlink()
            previous = stage.stat().st_size if stage.exists() else 0
            if previous < size:
                offset = start + previous
                with requests.get(file["url"], headers={"Range": f"bytes={offset}-{stop}"},
                                  timeout=(20, 45), stream=True) as response:
                    if response.status_code != 206:
                        raise ValueError(f"Expected HTTP 206, got {response.status_code}")
                    if response.headers.get("Content-Range") != f"bytes {offset}-{stop}/{file['size']}":
                        raise ValueError(f"Unexpected Content-Range {response.headers.get('Content-Range')}")
                    with stage.open("ab") as output:
                        copyfileobj(response.raw, output, length=2**20)
                    if stage.stat().st_size != size:
                        raise ValueError("Partial wheel chunk")
            stage.replace(dest)
            return dest
        except (requests.RequestException, HTTPError, OSError, ValueError) as exc:
            print(f"{file['filename']} {start} try {attempt + 1}: {exc}", flush=True)
            sleep(min(10, 2**attempt))
    raise RuntimeError(f"Wheel range failed: {file['filename']} {start}")


def select_file(package, version):
    response = requests.get(f"https://pypi.org/pypi/{package}/{version}/json", timeout=20)
    response.raise_for_status()
    for file in response.json()["urls"]:
        name = file["filename"]
        python_compatible = any(tag in name for tag in ("cp312-cp312", "cp38-abi3", "py3-none"))
        if python_compatible and "manylinux" in name and name.endswith("x86_64.whl"):
            return file
    raise ValueError(f"No PyPI Linux wheel for {package} {version}")


def fetch_wheel(package, version):
    file = select_file(package, version)
    dest = root / file["filename"]
    if dest.exists():
        return
    chunk_bytes = 48 * 2**20
    starts = range(0, file["size"], chunk_bytes)
    with ThreadPoolExecutor(max_workers=7) as chunks:
        pending = [chunks.submit(fetch_chunk, file, start, min(start + chunk_bytes, file["size"]) - 1)
                   for start in starts]
    stage = dest.with_suffix(".assembling")
    with stage.open("wb") as output:
        for pending_chunk in pending:
            with pending_chunk.result().open("rb") as chunk:
                copyfileobj(chunk, output, length=2**20)
    with stage.open("rb") as wheel:
        if hashlib.file_digest(wheel, "sha256").hexdigest() != file["digests"]["sha256"]:
            raise RuntimeError(f"Hash mismatch for {file['filename']}")
    stage.replace(dest)
    for chunk in pending:
        chunk.result().unlink()
    print(f"Verified {file['filename']} ({file['size']} bytes)", flush=True)


with ThreadPoolExecutor(max_workers=3) as pool:
    pending = [pool.submit(fetch_wheel, package, version) for package, version in packages.items()]
    for wheel in pending:
        wheel.result()
