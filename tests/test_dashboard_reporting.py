from datetime import datetime, timedelta
from fastapi.testclient import TestClient

from app.audit import AuditStore
from app.config import ConfigStore
from app.reporting import generate_daily_pdf
from app.server import create_app
from tests.test_core import FakeDetector


def test_audit_store_records_and_aggregates_inspections(tmp_path):
    db_file = tmp_path / "test_audit.db"
    store = AuditStore(db_file)
    today = datetime.now().strftime("%Y-%m-%d")

    # Record compliant detection
    store.record("upper", {"goggles": "detected", "wrist": "detected", "shoes": "unknown"}, [{"class": "goggles", "confidence": 0.88}])
    # Record violation detection
    store.record("upper", {"goggles": "violation", "wrist": "detected", "shoes": "unknown"}, [{"class": "no_goggles", "confidence": 0.74}])

    summary = store.get_daily_summary(today)
    assert summary["date"] == today
    assert summary["total_inspections"] >= 2
    assert summary["violation_count"] >= 1
    assert summary["categories"]["goggles"]["violations"] >= 1


def test_pdf_generation_returns_valid_pdf_stream(tmp_path):
    db_file = tmp_path / "test_audit2.db"
    store = AuditStore(db_file)
    today = datetime.now().strftime("%Y-%m-%d")
    summary = store.get_daily_summary(today)

    pdf_bytes = generate_daily_pdf(today, summary)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 500
    assert pdf_bytes.startswith(b"%PDF")


def test_unknown_frames_and_empty_days_never_report_compliance(tmp_path):
    store = AuditStore(tmp_path / "audit.db")
    today = datetime.now().strftime("%Y-%m-%d")
    assert not store.record("upper", {}, [])
    summary = store.get_daily_summary(today)
    assert summary["total_inspections"] == 0
    assert summary["compliance_rate"] is None
    assert summary["categories"]["goggles"]["rate"] is None
    assert store.get_available_dates() == [today]


def test_retention_and_duplicate_observations(tmp_path):
    store = AuditStore(tmp_path / "audit.db")
    now = datetime.now()
    old_time = (now - timedelta(days=31)).timestamp()
    recent_time = (now - timedelta(days=29)).timestamp()
    summary = {"goggles": "violation", "wrist": "violation"}
    detections = [{"class": "no_goggles", "confidence": .8},
                  {"class": "not_empty_wrist", "confidence": .8}]
    for name in ("old.jpg", "recent.jpg"):
        (tmp_path / name).write_bytes(b"evidence")
    assert store.record("upper", summary, detections, old_time, image_filename="old.jpg")
    assert store.record("upper", summary, detections, recent_time, image_filename="recent.jpg")
    assert not store.record("upper", summary, detections, recent_time + .5)
    assert store.purge_expired(now.timestamp(), tmp_path) == 1
    assert not (tmp_path / "old.jpg").exists()
    assert (tmp_path / "recent.jpg").exists()
    recent = store.get_daily_summary(datetime.fromtimestamp(recent_time).strftime("%Y-%m-%d"))
    assert recent["violation_count"] == 1
    assert sum(entry["percentage"] for entry in recent["violations_by_type"]) == 100
    store.backup_to(tmp_path / "backup.db")
    assert AuditStore(tmp_path / "backup.db").get_daily_summary(recent["date"]) == recent


def test_dashboard_api_endpoints(tmp_path):
    app = create_app(
        store=ConfigStore(tmp_path / "settings.json"),
        detector=FakeDetector(),
        initialize=False,
        scratch_root=tmp_path / "scratch",
    )
    with TestClient(app) as client:
        # Dates endpoint
        res = client.get("/api/dashboard/dates")
        assert res.status_code == 200
        assert "dates" in res.json()
        assert len(res.json()["dates"]) > 0

        # Summary endpoint
        res = client.get("/api/dashboard/summary")
        assert res.status_code == 200
        data = res.json()
        assert "total_inspections" in data
        assert "compliance_rate" in data
        assert "categories" in data
        assert "hourly" in data

        # PDF download endpoint
        res = client.get("/api/reports/daily/pdf")
        assert res.status_code == 200
        assert res.headers["content-type"] == "application/pdf"
        assert res.content.startswith(b"%PDF")

        # Email config endpoints
        res = client.get("/api/reports/email-config")
        assert res.status_code == 200
        cfg = res.json()
        assert "schedule_time" in cfg
        assert isinstance(cfg["schedule_time"], str) and len(cfg["schedule_time"]) == 5
