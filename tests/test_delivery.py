import base64
from datetime import datetime
import hashlib
import json
import zipfile

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from app.audit import AuditStore
from app.data_management import create_backup, restore_backup
from app.secrets import protect, unprotect
from app.updates import canonical, verify_manifest
from app import updates


def test_release_signature_and_hash_metadata():
    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    payload = {"schema": 1, "assets": {"upper": {
        "filename": "upper.pt", "version": "1.1.0", "min_app": "1.0.0", "max_app": "1.9.9",
        "url": "https://example.com/upper.pt", "size": 3, "sha256": hashlib.sha256(b"new").hexdigest(),
    }}}
    envelope = {"manifest": payload, "signature": base64.b64encode(private.sign(canonical(payload))).decode()}
    assert verify_manifest(envelope, base64.b64encode(public).decode()) == payload
    payload["assets"]["upper"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="signature"):
        verify_manifest(envelope, base64.b64encode(public).decode())


def test_backup_restore_preserves_previous_data(tmp_path):
    configs = tmp_path / "config"
    backup_dir = tmp_path / "backups"
    store = AuditStore(configs / "audit_log.db")
    today = datetime.now().strftime("%Y-%m-%d")
    assert store.record("upper", {"goggles": "detected"}, [{"class": "goggles", "confidence": .9}])
    (configs / "settings.json").write_text(json.dumps({"example": "original"}))
    backup = create_backup(configs, backup_dir)
    (configs / "settings.json").write_text(json.dumps({"example": "changed"}))
    previous = restore_backup(backup, configs, backup_dir)
    assert previous.is_file()
    assert json.loads((configs / "settings.json").read_text())["example"] == "original"
    assert AuditStore(configs / "audit_log.db").get_daily_summary(today)["total_inspections"] == 1
    bad_archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_archive, "w") as archive:
        archive.writestr("../settings.json", "bad")
    with pytest.raises(ValueError, match="unsupported"):
        restore_backup(bad_archive, configs, backup_dir)


def test_windows_credentials_round_trip():
    import os
    if os.name != "nt":
        pytest.skip("DPAPI requires Windows")
    encoded = protect("example-only-secret")
    assert "example-only-secret" not in encoded
    assert unprotect(encoded) == "example-only-secret"


def test_failed_model_candidate_keeps_active_selection(monkeypatch, tmp_path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    active = tmp_path / "active_models.json"
    for name in ("upper.pt", "lower.pt", "yolo11n.pt"):
        (model_dir / name).write_bytes(b"original")
    monkeypatch.setattr(updates, "MODEL_DIR", model_dir)
    monkeypatch.setattr(updates, "ACTIVE_MODELS", active)
    monkeypatch.setattr(updates, "model_path", lambda name: model_dir / name)
    monkeypatch.setattr(updates, "check_updates", lambda: {
        "installed": {"application": "1.0.0", "upper": "1.0.0", "lower": "1.0.0", "person": "1.0.0"},
        "available": {"upper": {"version": "1.1.0", "compatible": True}},
    })
    monkeypatch.setattr(updates, "download_verified", lambda asset, destination: destination.write_bytes(b"candidate"))

    class Detector:
        def load(self, directory=None):
            self.directory = directory

        def verify_models(self):
            raise RuntimeError("candidate failed")

    detector = Detector()
    with pytest.raises(RuntimeError, match="candidate failed"):
        updates.apply_models(detector, ["upper"])
    assert detector.directory is None
    assert not active.exists()
    assert (model_dir / "upper.pt").read_bytes() == b"original"
