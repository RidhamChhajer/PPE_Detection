"""Verify and apply releases issued by the configured Bekaert publisher."""

import base64
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from app.paths import ACTIVE_MODELS, DATA_ROOT, MODEL_DIR, ROOT, model_path

RELEASE_FILE = ROOT / "release.json"
UPDATE_DIR = DATA_ROOT / "updates"
FILENAMES = {"upper": "upper.pt", "lower": "lower.pt", "person": "yolo11n.pt", "application": "PPE_Detection_Setup.exe"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d+\.\d+\.\d+", value):
        raise ValueError("Release version must be three numeric components")
    return tuple(map(int, value.split(".")))


def canonical(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def require_https(url):
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Release downloads require a valid HTTPS URL")


def verify_manifest(envelope, public_key):
    try:
        payload = envelope["manifest"]
        key = Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key, validate=True))
        key.verify(base64.b64decode(envelope["signature"], validate=True), canonical(payload))
    except (KeyError, TypeError, ValueError, InvalidSignature) as exc:
        raise ValueError("Release manifest signature verification failed") from exc
    if not isinstance(payload, dict) or payload.get("schema") != 1 or not isinstance(payload.get("assets"), dict):
        raise ValueError("Unsupported release manifest")
    for name, asset in payload["assets"].items():
        if name not in FILENAMES or asset["filename"] != FILENAMES[name]:
            raise ValueError("Unrecognized release asset")
        version(asset["version"])
        version(asset["min_app"])
        version(asset["max_app"])
        require_https(asset["url"])
        if not re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]) or not isinstance(asset["size"], int) or not 0 < asset["size"] <= 10 * 1024**3:
            raise ValueError("Invalid asset checksum or size")
    return payload


def fetch_manifest(config):
    key = config.get("manifest_public_key")
    if not key:
        raise RuntimeError("The release signing key has not been configured for this build.")
    require_https(config["manifest_url"])
    with urlopen(config["manifest_url"], timeout=15) as response:
        require_https(response.geturl())
        data = response.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError("Release manifest exceeds size limit")
    return verify_manifest(json.loads(data), key)


def download_verified(asset, destination):
    destination = Path(destination)
    require_https(asset["url"])
    if destination.exists():
        raise ValueError("Staging destination already exists")
    digest = hashlib.sha256()
    received = 0
    try:
        with urlopen(asset["url"], timeout=60) as response, destination.open("xb") as output:
            require_https(response.geturl())
            while chunk := response.read(1024 * 1024):
                received += len(chunk)
                if received > asset["size"]:
                    raise ValueError("Downloaded asset exceeds signed size")
                output.write(chunk)
                digest.update(chunk)
        if received != asset["size"] or digest.hexdigest() != asset["sha256"]:
            raise ValueError("Downloaded asset failed integrity verification")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination


def installed_release():
    config = read_json(RELEASE_FILE)
    models = dict(config["model_versions"])
    if ACTIVE_MODELS.is_file():
        models.update(read_json(ACTIVE_MODELS)["versions"])
    return {"application": config["app_version"], **models}


def check_updates():
    config = read_json(RELEASE_FILE)
    installed = installed_release()
    payload = fetch_manifest(config)
    available = {}
    for name, asset in payload["assets"].items():
        if version(asset["version"]) <= version(installed[name]):
            continue
        compatible = version(asset["min_app"]) <= version(installed["application"]) <= version(asset["max_app"])
        available[name] = {**asset, "compatible": compatible}
    return {"installed": installed, "available": available, "notes": payload.get("notes", "")}


def apply_models(detector, names):
    updates = check_updates()
    chosen = {name: updates["available"].get(name) for name in names}
    if not chosen or any(name not in {"upper", "lower", "person"} or not asset or not asset["compatible"] for name, asset in chosen.items()):
        raise ValueError("Selected model update is unavailable or incompatible")
    sets = MODEL_DIR / "sets"
    sets.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="set-", dir=sets))
    try:
        for name in ("upper", "lower", "person"):
            filename = FILENAMES[name]
            if name in chosen:
                download_verified(chosen[name], stage / filename)
            else:
                shutil.copy2(model_path(filename), stage / filename)
        detector.load(stage)
        detector.verify_models()
        versions = {name: value for name, value in updates["installed"].items() if name != "application"}
        versions.update({name: asset["version"] for name, asset in chosen.items()})
        previous = read_json(ACTIVE_MODELS)["directory"] if ACTIVE_MODELS.exists() else None
        temporary = ACTIVE_MODELS.with_suffix(".tmp")
        temporary.write_text(json.dumps({"directory": stage.name, "previous": previous, "versions": versions}, indent=2), encoding="utf-8")
        os.replace(temporary, ACTIVE_MODELS)
    except Exception:
        detector.load()
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return installed_release()


def stage_application():
    update = check_updates()["available"].get("application")
    if not update or not update["compatible"]:
        raise ValueError("An application upgrade is not available for this version")
    UPDATE_DIR.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="application-", dir=UPDATE_DIR))
    return download_verified(update, folder / FILENAMES["application"])
