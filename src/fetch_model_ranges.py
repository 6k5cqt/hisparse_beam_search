import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from time import sleep

import requests
from huggingface_hub import HfApi, hf_hub_url, snapshot_download

parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", type=Path, default=Path("runs/setup"))
args = parser.parse_args()
record = args.run_dir / "model.json"
repo, revision = (json.loads(record.read_text())[key] for key in ("repo", "revision"))
metadata = HfApi().model_info(repo, revision=revision, files_metadata=True)
weights = [item for item in metadata.siblings if item.rfilename.startswith("model-") and item.rfilename.endswith(".safetensors")]
if not weights:
    raise RuntimeError(f"No sharded safetensors in {repo}@{revision}")
directory = Path(".cache/checkpoints") / revision
directory.mkdir(parents=True, exist_ok=True)
small = Path(snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.model", "*.txt", "*.jinja"]))
for file in small.iterdir():
    link = directory / file.name
    if not link.exists():
        link.symlink_to(file.resolve())


def download_chunk(task):
    item, start, end = task
    cache = directory / f"{item.rfilename}.{start}.chunk"
    size = end - start + 1
    if cache.exists() and cache.stat().st_size == size:
        return cache
    url = hf_hub_url(repo, item.rfilename, revision=revision)
    temporary = cache.with_suffix(".partial")
    for attempt in range(8):
        try:
            with requests.get(url, params={"range_start": start}, headers={"Range": f"bytes={start}-{end}"},
                              stream=True, timeout=(15, 45)) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{item.size}":
                    raise ValueError(f"unexpected range response {response.status_code} {response.headers.get('Content-Range')}")
                with temporary.open("wb") as file:
                    for block in response.iter_content(chunk_size=2**20):
                        file.write(block)
            if temporary.stat().st_size != size:
                raise ValueError("truncated chunk")
            temporary.replace(cache)
            return cache
        except (requests.RequestException, ValueError) as error:
            print(f"Retry {attempt + 1} {item.rfilename} {start}: {type(error).__name__}", flush=True)
            sleep(min(2**attempt, 15))
    raise RuntimeError(f"Could not fetch {item.rfilename} at {start}")


chunk_size = 96 * 2**20
for item in weights:
    target = directory / item.rfilename
    if target.exists():
        continue
    tasks = [(item, start, min(start + chunk_size, item.size) - 1) for start in range(0, item.size, chunk_size)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        chunks = list(pool.map(download_chunk, tasks))
    staging = target.with_suffix(".assembling")
    with staging.open("wb") as file:
        for chunk in chunks:
            with chunk.open("rb") as source:
                copyfileobj(source, file, length=2**20)
    with staging.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != item.lfs.sha256:
            raise ValueError(f"Checksum mismatch for {item.rfilename}")
    staging.replace(target)
    for chunk in chunks:
        chunk.unlink()
    print(f"Verified {item.rfilename} ({item.size} bytes)", flush=True)
(args.run_dir / "model.path").write_text(str(directory.resolve()) + "\n")
