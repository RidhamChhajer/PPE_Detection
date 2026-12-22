"""Portable factory-data backup and offline restore."""

import argparse
from contextlib import closing
import json
import os
import shutil
import sqlite3
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from app.paths import BACKUP_DIR, CONFIG_DIR


def create_backup(config_dir=CONFIG_DIR, backup_dir=BACKUP_DIR):
    config_dir, backup_dir = Path(config_dir), Path(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    filename = backup_dir / f"ppe-backup-{datetime.now():%Y%m%d-%H%M%S}-{time.time_ns() % 1000000:06d}.zip"
    with tempfile.TemporaryDirectory(dir=backup_dir) as folder:
        stage = Path(folder)
        database = config_dir / "audit_log.db"
        if database.is_file():
            with closing(sqlite3.connect(database)) as source, closing(sqlite3.connect(stage / database.name)) as target:
                source.backup(target)
        for name in ("settings.json", "email_config.json"):
            source = config_dir / name
            if source.is_file():
                if name == "email_config.json" and os.name == "nt":
                    from app.secrets import protect
                    config = json.loads(source.read_text(encoding="utf-8"))
                    for key in ("smtp_pass", "emailjs_private_key"):
                        config[key] = protect(config.get(key, ""))
                    (stage / name).write_text(json.dumps(config), encoding="utf-8")
                else:
                    shutil.copy2(source, stage / name)
        output = stage / "backup.zip"
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in stage.iterdir():
                if path.is_file() and path != output:
                    archive.write(path, path.name)
            violations = config_dir / "violations"
            if violations.is_dir():
                for path in violations.glob("*.jpg"):
                    if path.is_file():
                        archive.write(path, f"violations/{path.name}")
        output.replace(filename)
    return filename


def restore_backup(archive_path, config_dir=CONFIG_DIR, backup_dir=BACKUP_DIR):
    """Restore only whitelisted backup members while the service is stopped."""
    config_dir = Path(config_dir)
    config_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config_dir.parent) as folder:
        stage = Path(folder) / "config"
        stage.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            seen = set()
            for member in archive.infolist():
                name = PurePosixPath(member.filename)
                allowed = (len(name.parts) == 1 and name.name in {"audit_log.db", "settings.json", "email_config.json"}) or (
                    len(name.parts) == 2 and name.parts[0] == "violations" and name.suffix.lower() == ".jpg")
                if not allowed or member.filename in seen or "\\" in member.filename or ":" in member.filename:
                    raise ValueError("Backup contains an unsupported file")
                seen.add(member.filename)
                destination = stage.joinpath(*name.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
        if not (stage / "audit_log.db").is_file():
            raise ValueError("Backup is missing its inspection database")
        with closing(sqlite3.connect(stage / "audit_log.db")) as conn:
            if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Backup database is damaged")
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='inspections'").fetchone() is None:
                raise ValueError("Backup database is not a PPE inspection database")
        previous = create_backup(config_dir, backup_dir) if config_dir.exists() else None
        rollback = Path(folder) / "previous"
        if config_dir.exists():
            config_dir.rename(rollback)
        try:
            stage.rename(config_dir)
        except OSError:
            if rollback.exists():
                rollback.rename(config_dir)
            raise
    return previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("backup", "restore"))
    parser.add_argument("archive", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        with urllib.request.urlopen("http://127.0.0.1:8876/api/health", timeout=2):
            raise RuntimeError("Exit PPE Detection before backing up or restoring its data.")
    except (OSError, ValueError):
        pass
    if args.action == "backup":
        print(create_backup())
    elif args.archive:
        print(f"Restore completed. Previous data backup: {restore_backup(args.archive)}")
    else:
        parser.error("restore requires the path to a backup ZIP")


if __name__ == "__main__":
    main()
