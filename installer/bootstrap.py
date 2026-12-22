"""Install verified dependencies into the private versioned Python runtime."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def run(*args):
    subprocess.run([str(sys.executable), *map(str, args)], check=True)


def setup(root, data, minimum_free=8 * 1024**3):
    if shutil.disk_usage(root).free < minimum_free:
        raise RuntimeError("At least 8 GB of available installation storage is required")
    memory = ctypes.c_ulonglong()
    if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(memory)):
        if memory.value < 8 * 1024**2:
            print("Warning: less than 8 GB system RAM detected; validate two-camera performance before use.")
    run("-m", "ensurepip", "--upgrade")
    run("-m", "pip", "install", "--disable-pip-version-check", "--upgrade", "pip==26.3.1")
    nvidia = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/nvidia-smi.exe"
    gpu = nvidia.is_file() and subprocess.run([str(nvidia), "-L"], capture_output=True).returncode == 0
    variants = ("cu128", "cpu") if gpu else ("cpu",)
    for variant in variants:
        try:
            run("-m", "pip", "install", "--disable-pip-version-check", "--no-deps", "--only-binary=:all:",
                f"torch==2.9.1+{variant}", f"torchvision==0.24.1+{variant}",
                "--index-url", f"https://download.pytorch.org/whl/{variant}")
            run("-m", "pip", "install", "--disable-pip-version-check", "--only-binary=:all:",
                "-r", root / "requirements.lock.txt")
            if variant == "cu128":
                run("-c", "import torch; assert torch.cuda.is_available(); torch.ones(1, device='cuda').add_(1); torch.cuda.synchronize()")
            break
        except subprocess.CalledProcessError:
            if variant == "cpu":
                raise
            run("-m", "pip", "uninstall", "-y", "torch", "torchvision")
    run("-m", "pip", "check")
    os.environ["PPE_DATA_ROOT"] = str(data)
    sys.path.insert(0, str(root))
    from app.inference import Detector
    from tools.download_models import sha256
    manifest = json.loads((root / "models/manifest.json").read_text(encoding="utf-8-sig"))
    for model in [*manifest["models"], manifest["person_model"]]:
        if sha256(root / "models" / model["filename"]) != model["sha256"]:
            raise RuntimeError(f"Bundled model checksum failed: {model['filename']}")
    detector = Detector()
    detector.load()
    detector.verify_models()
    marker = root.parent.parent / "active-release.json"
    previous = None
    if marker.exists():
        old = json.loads(marker.read_text(encoding="utf-8"))
        previous = old.get("current") if old.get("current") != root.name else old.get("previous")
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps({"current": root.name, "previous": previous}), encoding="utf-8")
    os.replace(temp, marker)
    print("Verified private runtime and all models. Installation is active.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    setup(Path(__file__).resolve().parent, args.data)
