"""Build a Windows installer from the tested local runtime and release assets."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent


def copy_runtime(base, destination):
    destination.mkdir()
    for path in base.iterdir():
        if path.is_file() and (path.suffix.lower() in {".exe", ".dll"} or path.name.lower().startswith("license")):
            shutil.copy2(path, destination / path.name)
    for name in ("Lib", "DLLs", "tcl"):
        source = base / name
        if source.is_dir():
            shutil.copytree(source, destination / name, ignore=shutil.ignore_patterns("site-packages", "__pycache__", "test", "tests"))
    subprocess.run([destination / "python.exe", "-I", "-c", "import ssl, sqlite3, ensurepip; print('Private Python runtime verified')"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iscc", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "win32" or sys.maxsize < 2**32:
        raise SystemExit("Build requires 64-bit Windows Python")
    release = json.loads((ROOT / "release.json").read_text(encoding="utf-8-sig"))
    version = release["app_version"]
    build_root = ROOT / "TEMPORARY" / "installer-build"
    build_root.mkdir(parents=True, exist_ok=True)
    payload = Path(tempfile.mkdtemp(prefix=f"{version}-", dir=build_root))
    target = payload / "release"
    target.mkdir()
    shutil.copytree(ROOT / "app", target / "app", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (target / "tools").mkdir()
    for name in ("download_models.py", "stop.py"):
        shutil.copy2(ROOT / "tools" / name, target / "tools" / name)
    models = target / "models"
    models.mkdir()
    for name in ("manifest.json", "upper.pt", "lower.pt", "yolo11n.pt"):
        shutil.copy2(ROOT / "models" / name, models / name)
    for name in ("requirements.txt", "requirements.lock.txt"):
        shutil.copy2(ROOT / name, target / name)
    if public_key := os.environ.get("PPE_RELEASE_PUBLIC_KEY"):
        release["manifest_public_key"] = public_key
    (target / "release.json").write_text(json.dumps(release, indent=2), encoding="utf-8")
    shutil.copy2(ROOT / "installer/bootstrap.py", target / "bootstrap.py")
    copy_runtime(Path(sys.base_prefix), target / "runtime")
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile", "--windowed",
                    "--hidden-import", "pystray._win32", "--name", "PPE Detection", "--distpath", str(payload),
                    "--workpath", str(payload / "pyinstaller"), "--specpath", str(payload), str(ROOT / "tools/launch.py")], check=True)
    output = ROOT / "dist"
    output.mkdir(exist_ok=True)
    subprocess.run([str(args.iscc.resolve()), f"/DReleaseVersion={version}", f"/DPayloadDir={payload}",
                    f"/DBuildOutput={output}", str(ROOT / "installer/setup.iss")], check=True)
    print(output / "PPE_Detection_Setup.exe")


if __name__ == "__main__":
    main()
