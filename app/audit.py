import json
from contextlib import closing
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from app.paths import CONFIG_DIR, VIOLATION_DIR

DB_PATH = CONFIG_DIR / "audit_log.db"
RETENTION_DAYS = 30
OBSERVED = "(goggles != 'unknown' OR wrist != 'unknown' OR shoes != 'unknown')"
CATEGORIES = (
    ("goggles", "Goggles Not on Eyes", "#F97316", "no_goggles"),
    ("wrist", "Wrist Accessory", "#F59E0B", "not_empty_wrist"),
    ("shoes", "No Safety Shoes", "#EF4444", "NOT_SAFETY_SHOE"),
)


def percentage(count, total):
    return round(count / total * 100, 1) if total else None


class AuditStore:
    def __init__(self, db_path=None):
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.lock = threading.RLock()
        self.last_recorded = {}
        self._init_db()

    def _get_connection(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, self._get_connection() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp REAL NOT NULL,
                date_str TEXT NOT NULL, hour INTEGER NOT NULL, minute INTEGER NOT NULL,
                view TEXT NOT NULL, goggles TEXT NOT NULL, wrist TEXT NOT NULL, shoes TEXT NOT NULL,
                is_compliant INTEGER NOT NULL, violation_types TEXT NOT NULL,
                detections_count INTEGER NOT NULL, raw_json TEXT, worker_id INTEGER,
                image_filename TEXT, is_demo INTEGER NOT NULL DEFAULT 0
            )""")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(inspections)")}
            for name, definition in (("worker_id", "INTEGER"), ("image_filename", "TEXT"),
                                     ("is_demo", "INTEGER NOT NULL DEFAULT 0")):
                if name not in columns:
                    conn.execute(f"ALTER TABLE inspections ADD COLUMN {name} {definition}")
            # The obsolete benchmark writer used these exact payloads on a single date.
            # Quarantine matching records without deleting or rewriting genuine inspections.
            samples = [
                ([{"class": "no_shoes", "confidence": 0.88}], "no_shoes", 15),
                ([{"class": "no_goggles", "confidence": 0.84}], "no_goggles", 30),
                ([{"class": "wrist_accessory", "confidence": 0.79}], "wrist_accessory", 45),
                ([{"class": "goggles", "confidence": 0.92},
                  {"class": "empty_wrist", "confidence": 0.89}], "", 10),
            ]
            for payload, violations, second in samples:
                conn.execute("""UPDATE inspections SET is_demo = 1
                    WHERE date_str = '2026-10-26' AND worker_id IS NULL AND image_filename IS NULL
                    AND hour BETWEEN 8 AND 17 AND goggles != 'unknown' AND wrist != 'unknown'
                    AND shoes != 'unknown' AND raw_json = ? AND violation_types = ?
                    AND CAST(timestamp AS INTEGER) % 60 = ?""",
                    (json.dumps(payload), violations, second))
            conn.execute("CREATE INDEX IF NOT EXISTS idx_date ON inspections(date_str)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ts ON inspections(timestamp)")
            conn.execute("CREATE TABLE IF NOT EXISTS expired_images (filename TEXT PRIMARY KEY)")
            conn.commit()

    def record(self, view, summary, detections, timestamp=None, worker_id=None, image_filename=None):
        """Store observed PPE evidence. Empty or unknown frames do not count as inspections."""
        now_ts = time.time() if timestamp is None else timestamp
        dt = datetime.fromtimestamp(now_ts)
        goggles, wrist, shoes = (summary.get(key, "unknown") for key in ("goggles", "wrist", "shoes"))
        states = (goggles, wrist, shoes)
        violations = sorted({class_name for (key, _, _, class_name), state in zip(CATEGORIES, states)
                             if state == "violation"})
        if all(state == "unknown" for state in states):
            return False
        with self.lock:
            key = (view, worker_id)
            last = self.last_recorded.get(key)
            if not image_filename and last and now_ts - last[0] < 1.5 and last[1] == states:
                return False
            try:
                with self._get_connection() as conn:
                    conn.execute("""INSERT INTO inspections (
                        timestamp, date_str, hour, minute, view, goggles, wrist, shoes,
                        is_compliant, violation_types, detections_count, raw_json, worker_id, image_filename
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (now_ts, dt.strftime("%Y-%m-%d"), dt.hour, dt.minute, view,
                         *states, int(not violations), ",".join(violations), len(detections),
                         json.dumps([{"class": d["class"], "confidence": round(d["confidence"], 2)}
                                     for d in detections]), worker_id, image_filename))
                self.last_recorded[key] = (now_ts, states)
                return True
            except (sqlite3.Error, OSError) as exc:
                print(f"[AuditStore] Failed to record inspection: {exc}")
                return False

    def get_available_dates(self):
        today = datetime.now().strftime("%Y-%m-%d")
        with self.lock, self._get_connection() as conn:
            dates = [row[0] for row in conn.execute(
                f"SELECT DISTINCT date_str FROM inspections WHERE is_demo = 0 AND {OBSERVED} ORDER BY date_str DESC")]
        return dates if today in dates else [today, *dates]

    def get_daily_summary(self, date_str):
        return {"date": date_str, **self._summary("date_str = ?", (date_str,))}

    def get_rolling_24h_summary(self, schedule_h, schedule_m):
        now = datetime.now()
        end = now.replace(hour=schedule_h, minute=schedule_m, second=0, microsecond=0)
        if end > now:
            end -= timedelta(days=1)
        start = end - timedelta(days=1)
        return {"date": end.strftime("%Y-%m-%d"), "window_start": start.strftime("%Y-%m-%d %H:%M"),
                "window_end": end.strftime("%Y-%m-%d %H:%M"),
                **self._summary("timestamp >= ? AND timestamp < ?", (start.timestamp(), end.timestamp()))}

    def _summary(self, period, params):
        where = f"{period} AND is_demo = 0 AND {OBSERVED}"
        category_columns = ", ".join(
            f"SUM(CASE WHEN {key} = '{state}' THEN 1 ELSE 0 END) AS {key}_{label}"
            for key, _, _, _ in CATEGORIES for state, label in (("detected", "compliant"), ("violation", "violations")))
        with self.lock, self._get_connection() as conn:
            agg = dict(conn.execute(f"""SELECT COUNT(*) AS total, SUM(is_compliant) AS compliant,
                SUM(1 - is_compliant) AS violations, {category_columns}
                FROM inspections WHERE {where}""", params).fetchone())
            hourly_map = {row["hour"]: dict(row) for row in conn.execute(f"""SELECT hour,
                COUNT(*) AS total, SUM(is_compliant) AS compliant, SUM(1 - is_compliant) AS violations
                FROM inspections WHERE {where} GROUP BY hour""", params)}
            recent = [{"id": row["id"], "time": datetime.fromtimestamp(row["timestamp"]).strftime("%H:%M:%S"),
                       "view": row["view"], "violations": row["violation_types"].split(",") if row["violation_types"] else [],
                       "summary": {key: row[key] for key, _, _, _ in CATEGORIES},
                       "details": json.loads(row["raw_json"] or "[]"), "worker_id": row["worker_id"],
                       "image_filename": row["image_filename"]}
                      for row in conn.execute(f"""SELECT * FROM inspections WHERE {where} AND is_compliant = 0
                          ORDER BY timestamp DESC LIMIT 50""", params)]
        total, compliant, violations = (agg[key] or 0 for key in ("total", "compliant", "violations"))
        peak = max((row["violations"] for row in hourly_map.values()), default=0)
        peak_hour = next((f"{hour:02d}:00" for hour in range(24)
                          if peak and hourly_map.get(hour, {}).get("violations") == peak), None)
        hourly = []
        for hour in range(24):
            slot = f"{hour:02d}:00"
            item = hourly_map.get(hour, {"total": 0, "compliant": 0, "violations": 0})
            hourly.append({"hour": slot, "slot": f"{slot}-{(hour + 1) % 24:02d}:00",
                           "total": item["total"], "compliant": item["compliant"],
                           "violations": item["violations"], "is_peak": slot == peak_hour})
        category_totals = {}
        for key, _, _, _ in CATEGORIES:
            good = agg[f"{key}_compliant"] or 0
            bad = agg[f"{key}_violations"] or 0
            category_totals[key] = {"compliant": good, "violations": bad, "rate": percentage(good, good + bad)}
        total_category_violations = sum(item["violations"] for item in category_totals.values())
        by_type = [{"key": key, "label": label, "count": category_totals[key]["violations"],
                    "percentage": percentage(category_totals[key]["violations"], total_category_violations) or 0,
                    "color": color} for key, label, color, _ in (CATEGORIES[2], CATEGORIES[0], CATEGORIES[1])]
        return {"total_inspections": total, "compliant_count": compliant, "violation_count": violations,
                "compliance_rate": percentage(compliant, total), "violation_rate": percentage(violations, total),
                "peak_hour": peak_hour, "peak_violations": peak, "violations_by_type": by_type,
                "categories": category_totals, "hourly": hourly, "recent_violations": recent}

    def purge_expired(self, now=None, violation_dir=None):
        """Retain a rolling 30-day history; retry failed evidence cleanup on the next run."""
        cutoff = (time.time() if now is None else now) - RETENTION_DAYS * 86400
        directory = Path(violation_dir) if violation_dir is not None else VIOLATION_DIR
        with self.lock, self._get_connection() as conn:
            conn.execute("""INSERT OR IGNORE INTO expired_images(filename)
                SELECT image_filename FROM inspections WHERE timestamp < ? AND image_filename IS NOT NULL""", (cutoff,))
            removed = conn.execute("DELETE FROM inspections WHERE timestamp < ?", (cutoff,)).rowcount
            conn.commit()
            for row in conn.execute("SELECT filename FROM expired_images").fetchall():
                name = row[0]
                if Path(name).name != name or not name.lower().endswith(".jpg"):
                    continue
                if conn.execute("SELECT 1 FROM inspections WHERE image_filename = ?", (name,)).fetchone():
                    continue
                try:
                    (directory / name).unlink(missing_ok=True)
                except OSError as exc:
                    print(f"[AuditStore] Could not remove expired evidence: {exc}")
                    continue
                conn.execute("DELETE FROM expired_images WHERE filename = ?", (name,))
            conn.commit()
        return removed

    def backup_to(self, destination):
        """Use SQLite's online backup API to copy a consistent database snapshot."""
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, closing(self._get_connection()) as source, closing(sqlite3.connect(destination)) as target:
            source.backup(target)


audit_store = AuditStore()
