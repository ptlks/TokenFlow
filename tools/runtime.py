import json
import subprocess
import zipfile
from pathlib import Path
from bootstrap import ROOT, download

target = ROOT / "cudart-llama-b13689-bin-ubuntu-cuda-12.8-x64"
target.mkdir(exist_ok=True)
for package, version in [("nvidia-cuda-runtime-cu12", "12.8.90"), ("nvidia-cublas-cu12", "12.8.4.1")]:
    info = download(f"https://pypi.org/pypi/{package}/{version}/json", ROOT / (package + ".json"))
    wheel = next(item for item in json.loads(info.read_text())["urls"]
                 if "linux" in item["filename"] and "x86_64" in item["filename"])
    path = ROOT / wheel["filename"]
    if not path.exists():
        for mirror in ["https://pypi.tuna.tsinghua.edu.cn/simple", "https://mirrors.aliyun.com/pypi/simple"]:
            result = subprocess.run(["pip", "download", "--no-deps", "--only-binary=:all:", "--index-url",
                                     mirror, "--retries", "0", "--timeout", "12", "--no-cache-dir",
                                     "-d", str(ROOT), package + "==" + version])
            if result.returncode == 0:
                break
    download(wheel["url"], path, "sha256:" + wheel["digests"]["sha256"])
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if member.endswith(".so.12"):
                with archive.open(member) as source, (target / Path(member).name).open("wb") as output:
                    while data := source.read(1024 * 1024):
                        output.write(data)
    print("Verified", package, flush=True)
