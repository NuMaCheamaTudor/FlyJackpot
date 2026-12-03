"""Bounded public reward-data inventory; never download or fit the full archives."""
import collections
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "248a226ae1617776534ec3f179c53228b8761d39"


def request(url, headers=None):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "FlyJackpot-research", **(headers or {})}), timeout=40)


class RangeReader(io.RawIOBase):
    """Seekable HTTP ranges for Python's ZIP64-aware directory/CRC reader."""
    def __init__(self, url, size):
        self.url, self.size, self.position, self.transferred = url, size, 0, 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset + (self.position if whence == 1 else self.size if whence == 2 else 0)
        if not 0 <= self.position <= self.size:
            raise ValueError("Invalid archive seek")
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        size = min(self.size-self.position, size if size >= 0 else self.size-self.position)
        if size == 0:
            return b""
        if size > 20_000_000 or self.transferred + size > 30_000_000:
            raise ValueError("Remote archive inventory budget exceeded")
        end = self.position + size - 1
        with request(self.url, {"Range": f"bytes={self.position}-{end}"}) as response:
            expected = f"bytes {self.position}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Server did not honor exact bounded range; full download refused")
            data = response.read(size+1)
        if len(data) != size:
            raise ValueError("Truncated remote range")
        self.position += size
        self.transferred += size
        return data


def main():
    from scipy.io import loadmat, whosmat
    output = ROOT/"results/circuits"
    local = ROOT/"results/local/circuits"
    local.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    records, samples = {}, []
    for name, rid in [("reward_data", 7449214), ("reward_code", 7986372)]:
        with request(f"https://zenodo.org/api/records/{rid}") as r:
            metadata = json.load(r)
        file = metadata["files"][0]
        reader = RangeReader(file["links"]["self"], file["size"])
        with zipfile.ZipFile(reader) as archive:
            files = archive.infolist()
            inventory = [{"path": f.filename, "uncompressed_bytes": f.file_size, "compressed_bytes": f.compress_size} for f in files]
            (local/f"{name}_archive_inventory.json").write_text(json.dumps(inventory, indent=2)+"\n")
            records[name] = {"record_id": rid, "url": metadata["links"]["self_html"], "license": metadata["metadata"].get("license"),
                             "files": [{"name": file["key"], "bytes": file["size"], "publisher_checksum": file["checksum"]}],
                             "downloaded_full": False, "inventory_status": "ZIP64-aware central directory inspected", "entries": len(files),
                             "extensions": dict(collections.Counter(Path(f.filename).suffix for f in files))}
            if name == "reward_data":
                records["data_figure_groups"] = dict(collections.Counter(f.filename.split("/")[1] for f in files if len(f.filename.split("/")) > 2))
                chosen = [f for f in files if f.filename.endswith(".mat") and "odor_crossing" in f.filename and 1000 < f.file_size < 10000][:1]
                chosen += [f for f in files if f.filename.endswith(".csv") and 0 < f.file_size < 100000][:1]
                for f in chosen:
                    data = archive.read(f)  # zipfile verifies the empirical sample CRC
                    path = ROOT/"data/raw/reward_samples"/Path(f.filename).name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    sample = {"archive_path": f.filename, "local_path": str(path.relative_to(ROOT)), "bytes": len(data),
                              "sha256": hashlib.sha256(data).hexdigest(), "zip_crc_verified": True}
                    if f.filename.endswith(".mat"):
                        sample["variables"] = [{"name": n, "shape": s, "type": t} for n, s, t in whosmat(io.BytesIO(data))]
                        sample["structure_fields"] = {k: list(v.dtype.names or []) for k, v in loadmat(io.BytesIO(data)).items() if not k.startswith("_")}
                    else:
                        sample["first_lines"] = data.decode().splitlines()[:3]
                    samples.append(sample)
            records[name]["range_bytes_transferred"] = reader.transferred
        print(name, len(files), "entries", reader.transferred, "bytes transferred", flush=True)
    with request(f"https://api.github.com/repos/rajagopalana/TurnerLabCode/git/trees/{COMMIT}?recursive=1") as r:
        tree = json.load(r)
    paths = [x for x in tree["tree"] if x["type"] == "blob"]
    records["repository"] = {"commit": COMMIT, "files": len(paths), "extensions": dict(collections.Counter(Path(x["path"]).suffix for x in paths)),
                             "license_files": [x["path"] for x in paths if "license" in x["path"].lower()]}
    records["inspected_code"] = []
    for suffix in ["Analysis/Rajagopalan2022_main.m", "BaitedReward_operantMatching.m"]:
        for item in [x for x in paths if x["path"].endswith(suffix)][:1]:
            with request(f"https://raw.githubusercontent.com/rajagopalana/TurnerLabCode/{COMMIT}/{item['path']}") as r:
                text = r.read().decode()
            (local/Path(item["path"]).name).write_text(text)
            records["inspected_code"].append({"path": item["path"], "lines": len(text.splitlines()),
                 "data_access_lines": [line.strip() for line in text.splitlines() if any(k in line.lower() for k in ["load(", "reward", "choice", "genotype", "trial"])][:35]})
    records["data_samples"] = samples
    records["archive_directories_local"] = [str((local/f"{name}_archive_inventory.json").relative_to(ROOT)) for name in ["reward_data", "reward_code"]]
    records["future_use"] = {"assessment": "Per-fly session and figure-group files can support future behavioral calibration and validation split by animal/session and reward contingency, after reviewing exclusions and field semantics. MAT/CSV samples are accessible and checked. No neural release-ID mapping or near-miss assay is established.",
                             "fitted_models": False, "archive_integrity": "Publisher MD5 recorded; complete archives not downloaded, whole-file checksums not independently verified."}
    (output/"reward_inventory.json").write_text(json.dumps(records, indent=2)+"\n")


if __name__ == "__main__":
    main()
