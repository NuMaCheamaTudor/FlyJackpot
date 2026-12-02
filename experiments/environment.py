"""Record nonidentifying local resources and scientific package versions."""
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import psutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(ROOT)
    hardware = subprocess.run(["system_profiler", "SPHardwareDataType"], capture_output=True, text=True, check=True).stdout
    safe_hardware = [s.strip() for s in hardware.splitlines() if any(s.strip().startswith(p) for p in ("Model Name:","Model Identifier:","Chip:","Total Number of Cores:","Memory:"))]
    gpu = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True, check=True).stdout
    safe_gpu = [s.strip() for s in gpu.splitlines() if any(s.strip().startswith(p) for p in ("Chipset Model:","Total Number of Cores:","Metal:"))]
    result = dict(
        platform=platform.platform(), architecture=platform.machine(), python=platform.python_version(),
        executable=str(Path(sys.executable).relative_to(ROOT)), logical_cpus=os.cpu_count(),
        physical_cpus=psutil.cpu_count(logical=False), total_ram_bytes=memory.total,
        available_ram_bytes_at_audit=memory.available, disk_total_bytes=disk.total, disk_free_bytes=disk.free,
        hardware=safe_hardware, gpu=safe_gpu,
        gpu_compute="Apple Metal available; CUDA absent; MuJoCo dynamics and original Brian2 Cython model use CPU. No GPU neural benchmark performed.",
        tooling={p:shutil.which(p) for p in ["uv","git","clang","ffmpeg","brew"]},
        packages={d.metadata["Name"]:d.version for d in distributions()},
        sandbox_observation="Default sandbox stalls native graphics imports on Cocoa/XPC services. FlyGym rendering rerun successfully with approved native access. Some sysctl/resource queries also require native access.",
    )
    interpreters = [shutil.which(p) for p in ["python3","python3.13","python3.14","python3.15"]]
    interpreters += ["/usr/bin/python3", str(ROOT/".cache/python/cpython-3.10.19-macos-aarch64-none/bin/python3.10"),sys.executable]
    result["available_python_interpreters"] = {
        path:subprocess.run([path,"--version"],capture_output=True,text=True,check=True).stdout.strip()
        for path in dict.fromkeys(p for p in interpreters if p and Path(p).exists())
    }
    out = ROOT/"results/environment.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k != "packages"},indent=2))


if __name__ == "__main__":
    main()
