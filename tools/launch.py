"""Start the local service and keep a Windows tray controller available."""

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

FROZEN = getattr(sys, "frozen", False)
ROOT = Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("PPE_DATA_ROOT", str(Path(os.environ.get("PROGRAMDATA", "C:/ProgramData")) / "PPE Detection") if FROZEN else str(ROOT)))
URL = "http://127.0.0.1:8876"


def release_root(previous=False):
    if not FROZEN:
        return ROOT
    marker = ROOT / "active-release.json"
    state = json.loads(marker.read_text(encoding="utf-8"))
    name = state.get("previous" if previous else "current")
    if not name or Path(name).name != name:
        raise RuntimeError("No valid installed release. Run the PPE Detection installer to repair it.")
    return ROOT / "releases" / name


def release_python(root):
    return root / "runtime" / "python.exe" if FROZEN else Path(sys.executable)


def request(path, method="GET", timeout=2):
    with urllib.request.urlopen(urllib.request.Request(URL + path, method=method), timeout=timeout) as response:
        return json.load(response)


def ready():
    try:
        return request("/api/health").get("application") == "ppe-guard"
    except (OSError, ValueError):
        return False


def notify_error(message):
    if os.name == "nt":
        ctypes.windll.user32.MessageBoxW(None, str(message), "PPE Detection System", 0x10)
    else:
        print(message)


def start_service(previous=False):
    if ready():
        return
    scratch = DATA_ROOT / "TEMPORARY"
    scratch.mkdir(parents=True, exist_ok=True)
    log_path = scratch / "server.log"
    if log_path.exists() and log_path.stat().st_size > 10 * 1024**2:
        os.replace(log_path, scratch / "server.previous.log")
    root = release_root(previous)
    python = release_python(root)
    if not python.exists():
        raise RuntimeError("Private Python runtime is missing. Repair the PPE Detection installation.")
    env = dict(os.environ, PPE_DATA_ROOT=str(DATA_ROOT), PYTHONPYCACHEPREFIX=str(scratch / "pycache"))
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen([str(python), "-m", "app.serve"], cwd=root, env=env,
                                   stdout=log, stderr=log,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    for _ in range(240):
        if ready():
            return
        if process.poll() is not None:
            break
        time.sleep(0.5)
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=15)
    if FROZEN and not previous:
        try:
            release_root(previous=True)
        except (OSError, ValueError, RuntimeError):
            pass
        else:
            start_service(previous=True)
            notify_error("The new release could not start. The previous installed release has been opened.")
            return
    raise RuntimeError(f"Application startup failed. See {log_path}.")


def tray():
    import pystray
    from PIL import Image, ImageDraw
    maintenance = threading.Event()

    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((4, 4, 60, 60), radius=13, fill="#0b2545")
    draw.line([(16, 33), (28, 45), (48, 20)], fill="#ffffff", width=6, joint="curve")

    def open_dashboard():
        webbrowser.open(URL)

    def stop_monitoring(icon, item):
        try:
            request("/api/live/stop", "POST", timeout=30)
            icon.notify("Camera monitoring stopped.")
        except (OSError, ValueError) as exc:
            notify_error(f"Could not stop monitoring: {exc}")

    def exit_application(icon, item):
        if ctypes.windll.user32.MessageBoxW(None, "Stop monitoring and exit PPE Detection?", "PPE Detection System", 0x24) != 6:
            return
        try:
            request("/api/application/exit", "POST", timeout=40)
        except (OSError, ValueError) as exc:
            notify_error(f"Could not exit: {exc}")

    def restore_data(icon, item):
        from tkinter import Tk, filedialog
        window = Tk()
        window.withdraw()
        try:
            archive = filedialog.askopenfilename(title="Restore PPE backup", filetypes=[("PPE backup", "*.zip")])
        finally:
            window.destroy()
        if not archive or ctypes.windll.user32.MessageBoxW(None, "Restore this backup? Existing data will first be backed up and monitoring will stop.", "PPE Detection", 0x24) != 6:
            return
        maintenance.set()
        try:
            request("/api/application/exit", "POST", timeout=40)
            for _ in range(60):
                if not ready():
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("Service did not shut down")
            root = release_root()
            subprocess.run([str(release_python(root)), "-m", "app.data_management", "restore", archive], cwd=root,
                           env=dict(os.environ, PPE_DATA_ROOT=str(DATA_ROOT)), check=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
            start_service()
            open_dashboard()
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            notify_error(f"Restore failed: {exc}")
            if not ready():
                start_service()
        finally:
            maintenance.clear()

    icon = pystray.Icon("ppe-detection", image, "PPE Detection System", pystray.Menu(
        pystray.MenuItem("Open dashboard", open_dashboard, default=True),
        pystray.MenuItem("Stop monitoring", stop_monitoring),
        pystray.MenuItem("Restore data from backup", restore_data),
        pystray.MenuItem("Exit application", exit_application),
    ))

    def watch_service():
        failures = 0
        while failures < 4:
            time.sleep(2)
            failures = 0 if maintenance.is_set() or ready() else failures + 1
        icon.stop()

    threading.Thread(target=watch_service, daemon=True).start()
    icon.run()


def main():
    if os.name != "nt":
        start_service()
        webbrowser.open(URL)
        return
    import msvcrt

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    with (DATA_ROOT / "launcher.lock").open("a+b") as lock:
        if os.fstat(lock.fileno()).st_size == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            for _ in range(120):
                if ready():
                    webbrowser.open(URL)
                    return
                time.sleep(0.5)
            raise RuntimeError("Another PPE Detection launcher is starting. Retry shortly.")
        start_service()
        webbrowser.open(URL)
        tray()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as exc:
        notify_error(exc)
        sys.exit(1)
