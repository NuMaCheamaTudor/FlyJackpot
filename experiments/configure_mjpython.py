"""Repair MuJoCo 3.2.3's macOS library search paths for uv standalone Python.

Run once with .venv/bin/python experiments/configure_mjpython.py after uv sync.
Only the local environment's launcher is patched; no packages/binaries are replaced.
"""
from importlib.metadata import version
from pathlib import Path
import sys


def main():
    if sys.platform != "darwin" or version("mujoco") != "3.2.3":
        raise SystemExit("This compatibility fix is only for macOS / MuJoCo 3.2.3.")
    launcher = Path(sys.prefix) / "bin/mjpython"
    library = Path(sys.base_prefix) / "lib/libpython3.11.dylib"
    if not library.is_file():
        raise SystemExit(f"Existing Python shared library not found: {library}")
    source = launcher.read_text()
    marker = "  # FlyJackpot: preserve uv Python and macOS system library lookup.\n"
    if marker not in source:
        anchor = "  pattern = re.compile("
        if source.count(anchor) != 1:
            raise SystemExit("Unrecognized mjpython launcher; left untouched.")
        fix = (marker + "  dyld_fallback_paths = [p for p in dyld_fallback_paths if p]\n"
               "  dyld_fallback_paths.extend([os.path.join(sys.base_prefix, 'lib'), '/usr/lib'])\n")
        launcher.write_text(source.replace(anchor, fix + anchor))
    print(f"Configured existing launcher: {launcher}")


if __name__ == "__main__":
    main()
