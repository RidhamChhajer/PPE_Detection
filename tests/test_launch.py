import os
import subprocess
import sys

import pytest

from tools import launch


@pytest.mark.skipif(os.name != "nt", reason="Windows byte-range lock")
def test_duplicate_launcher_reopens_dashboard(tmp_path, monkeypatch):
    lock = tmp_path / "launcher.lock"
    lock.write_bytes(b"0")
    script = (
        "import msvcrt, sys; "
        "f=open(sys.argv[1], 'r+b'); "
        "msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1); "
        "print('locked', flush=True); sys.stdin.readline()"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", script, str(lock)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "locked"
        opened = []
        monkeypatch.setattr(launch, "DATA_ROOT", tmp_path)
        monkeypatch.setattr(launch, "ready", lambda: True)
        monkeypatch.setattr(launch.webbrowser, "open", opened.append)
        launch.main()
        assert opened == [launch.URL]
    finally:
        holder.communicate(input="\n", timeout=10)
