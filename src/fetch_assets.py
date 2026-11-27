import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

kind = sys.argv[1]
repo, repo_type, files = {
    "model": ("mistralai/Mistral-7B-Instruct-v0.3", "model", ["*.json", "*.model", "model-*.safetensors"]),
    "gsm8k": ("openai/gsm8k", "dataset", ["main/train-*.parquet"]),
    "longbench": ("zai-org/LongBench", "dataset", ["data.zip"]),
}[kind]
record = Path("runs/setup") / f"{kind}.json"
if record.exists():
    revision = json.loads(record.read_text())["revision"]
else:
    revision = HfApi().repo_info(repo, repo_type=repo_type).sha
    record.write_text(json.dumps({"repo": repo, "revision": revision}, indent=2))
path = snapshot_download(repo, repo_type=repo_type, revision=revision, allow_patterns=files, max_workers=3)
print(path, flush=True)
(record.with_suffix(".path")).write_text(path + "\n")
