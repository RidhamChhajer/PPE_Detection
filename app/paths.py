"""Program resources and writable installation data."""

import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("PPE_DATA_ROOT", str(ROOT))).resolve()
CONFIG_DIR = DATA_ROOT / "config"
MODEL_DIR = DATA_ROOT / "models"
SCRATCH_DIR = DATA_ROOT / "TEMPORARY"
VIOLATION_DIR = CONFIG_DIR / "violations"
BACKUP_DIR = DATA_ROOT / "backups"
ACTIVE_MODELS = DATA_ROOT / "active_models.json"


def model_path(name):
    """Writable model overrides take priority over bundled release models."""
    if ACTIVE_MODELS.is_file():
        state = json.loads(ACTIVE_MODELS.read_text(encoding="utf-8"))
        folder = state["directory"]
        if Path(folder).name != folder or not folder.startswith("set-"):
            raise ValueError("Invalid active model set")
        return MODEL_DIR / "sets" / folder / name
    installed = MODEL_DIR / name
    return installed if installed.is_file() else ROOT / "models" / name
