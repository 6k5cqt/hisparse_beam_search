import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

root = Path(".cache/wheelhouse")
root.mkdir(parents=True, exist_ok=True)
logs = Path("runs/setup/wheels")
logs.mkdir(exist_ok=True)
name = "torch-2.10.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl"
wheel = root / name
metadata = "torch-2.10.0+cu130.dist-info/METADATA"
if not wheel.exists():
    for blob in Path(os.environ["PIP_CACHE_DIR"]).rglob("*.body"):
        if blob.stat().st_size < 600_000_000:
            continue
        try:
            with ZipFile(blob) as archive:
                if metadata in archive.namelist():
                    wheel.symlink_to(blob.resolve())
                    break
        except (OSError, ValueError):
            continue

base = [
    sys.executable, "-m", "pip", "--timeout", "120", "--retries", "8", "--resume-retries", "12",
    "download", "--no-deps", "--dest", str(root), "--progress-bar", "off",
    "--extra-index-url", "https://download.pytorch.org/whl/cu130",
]
if not wheel.exists():
    subprocess.run([*base, "torch==2.10.0+cu130"], check=True)
with ZipFile(wheel) as archive:
    lines = archive.read(metadata).decode().splitlines()
requirements = [
    line.split(": ", 1)[1].split(";", 1)[0].strip()
    for line in lines if line.startswith("Requires-Dist: ") and 'platform_system == "Linux"' in line
]


def fetch(requirement):
    package, version = requirement.split("==", 1)
    if any(root.glob(f"{package.replace('-', '_')}-{version}-*.whl")):
        return
    with (logs / f"{package}.log").open("a") as log:
        subprocess.run([*base, requirement], stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"Ready: {requirement}", flush=True)


with ThreadPoolExecutor(max_workers=8) as pool:
    list(pool.map(fetch, requirements))
