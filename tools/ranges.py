import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from bootstrap import ROOT, install

CHUNK = 1024 * 1024


def fetch(args):
    asset, start, stop = args
    path = ROOT / f"{asset['name']}.{start}"
    if not path.exists() or path.stat().st_size != stop-start:
        subprocess.run(["curl", "-fsSL", "--range", f"{start}-{stop-1}", "--max-time", "240",
                        "--connect-timeout", "15", "--retry", "4", "--retry-all-errors",
                        "-o", str(path), asset["browser_download_url"]], check=True)
    if path.stat().st_size != stop-start:
        raise RuntimeError("Unexpected range width")
    print(path.name, flush=True)
    return path


def resume(asset, workers):
    target = ROOT / asset["name"]
    if target.exists():
        return
    partial = Path(str(target) + ".part")
    prefix = partial.stat().st_size if partial.exists() else 0
    batches = []
    pos = prefix
    while pos < asset["size"]:
        path = ROOT / f"{asset['name']}.{pos}"
        count = path.stat().st_size if path.exists() else 0
        boundary = min(asset["size"], prefix + ((pos-prefix)//(8*CHUNK)+1)*8*CHUNK)
        stop = min(boundary, pos + (count or CHUNK))
        batches.append((asset, pos, stop))
        pos = stop
    combined = Path(str(target) + ".joined")
    pieces = list(workers.map(fetch, batches))
    with combined.open("wb") as output:
        if prefix:
            with partial.open("rb") as stream:
                output.write(stream.read(prefix))
        for piece in pieces:
            output.write(piece.read_bytes())
    with combined.open("rb") as stream:
        if "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest() != asset["digest"]:
            raise RuntimeError("Archive digest mismatch")
    if not target.exists():
        combined.rename(target)
        install(asset)
    for piece in pieces:
        piece.unlink()


if __name__ == "__main__":
    assets = json.loads((ROOT / "release.json").read_text())["assets"]
    with ThreadPoolExecutor(8) as workers:
        for asset in sorted(assets, key=lambda item: item["size"]):
            if "--engine-only" in sys.argv and asset["name"].startswith("cudart"):
                continue
            if asset["name"].endswith("ubuntu-cuda-12.8-x64.tar.gz"):
                resume(asset, workers)
