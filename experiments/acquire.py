"""Download only explicitly listed immutable inputs; never modify scientific raw data."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/datasets.json"


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(item):
    path = ROOT / item["local_path"]
    expected = item.get("sha256")
    if path.exists():
        if item.get("bytes") is not None and path.stat().st_size != item["bytes"]:
            raise ValueError(f"Unexpected byte count: {path}; raw file left untouched")
        if expected and digest(path) != expected:
            raise ValueError(f"Checksum mismatch: {path}; raw file left untouched")
        if item.get("md5") and digest(path, "md5") != item["md5"]:
            raise ValueError(f"Publisher MD5 mismatch: {path}; raw file left untouched")
        return {"id": item["id"], "bytes": path.stat().st_size, "sha256": digest(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    request = urllib.request.Request(item["url"], headers={"User-Agent": "FlyJackpot-research/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
        if item.get("bytes") is not None and partial.stat().st_size != item["bytes"]:
            raise ValueError(f"Unexpected byte count: {item['id']}")
        if expected and digest(partial) != expected:
            raise ValueError(f"SHA256 mismatch: {item['id']}")
        if item.get("md5") and digest(partial, "md5") != item["md5"]:
            raise ValueError(f"Publisher MD5 mismatch: {item['id']}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return {"id": item["id"], "bytes": path.stat().st_size, "sha256": digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["flywire", "shiu", "phase2", "all"])
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    records = []
    for item in manifest["files"]:
        if item.get("download", True) and (args.group == "all" or item["group"] == args.group):
            record = download(item)
            records.append(record)
            print(json.dumps(record), flush=True)
    output = ROOT / "results/local" / f"acquisition_{args.group}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
