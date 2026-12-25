import hashlib
import json
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / ".local"
TAG = "b13689"
REPO = "ggml-org/llama.cpp"


def download(url, path, digest=None):
    if not path.exists():
        partial = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--retry-all-errors",
                        "--connect-timeout", "12", "--max-time", "600",
                        "-C", "-", "-o", str(partial), url], check=True)
        partial.rename(path)
    if digest:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if "sha256:" + actual != digest:
            raise ValueError(f"Digest mismatch: {path}")
    return path


def install(asset):
    archive = download(asset["browser_download_url"], ROOT / asset["name"], asset["digest"])
    with tarfile.open(archive) as bundle:
        bundle.extractall(ROOT, filter="data")
    print("Installed", archive.name, flush=True)


def headers():
    archive = download(f"https://codeload.github.com/{REPO}/tar.gz/refs/tags/{TAG}", ROOT / "source.tar.gz")
    with tarfile.open(archive) as bundle:
        for member in bundle:
            if member.isfile() and member.name.endswith(".h") and "/include/" in member.name:
                bundle.extract(member, ROOT, filter="data")


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    release = download(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}", ROOT / "release.json")
    assets = [asset for asset in json.loads(release.read_text())["assets"]
              if asset["name"].endswith("ubuntu-cuda-12.8-x64.tar.gz")]
    if len(assets) != 2:
        raise RuntimeError("Unexpected release assets")
    with ThreadPoolExecutor(3) as pool:
        source = pool.submit(headers)
        list(pool.map(install, assets))
        source.result()
