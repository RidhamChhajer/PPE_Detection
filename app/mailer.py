import asyncio
import base64
import json
import os
import smtplib
import socket
import tempfile
import threading
from datetime import datetime, timedelta
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.paths import CONFIG_DIR
from app.secrets import PREFIX, protect, unprotect

CONFIG_FILE = CONFIG_DIR / "email_config.json"
SECRET_FIELDS = ("smtp_pass", "emailjs_private_key")

DEFAULT_CONFIG = {
    "enabled": False,
    "service": "smtp",  # "smtp" or "emailjs"
    "schedule_time": "05:30",
    "recipients": [],
    "smtp_host": "smtp.gmail.com",
    "smtp_port": 587,
    "smtp_user": "",
    "smtp_pass": "",
    "smtp_use_tls": True,
    "emailjs_service_id": "",
    "emailjs_template_id": "",
    "emailjs_public_key": "",
    "emailjs_private_key": "",
    "last_sent_at": None,
    "last_status": "No scheduled delivery yet",
    "last_attempt_date": None,
}


def parse_schedule_time(sched_input: str) -> tuple[int, int, str]:
    """
    Parses arbitrary human or HTML5 time input into (hour, minute, "HH:MM").
    Supports 24h ('05:30', '17:45'), 12h with AM/PM ('7:30 PM', '7:30pm', '7am'),
    and dot-delimited times ('07.30').
    """
    raw = str(sched_input or "05:30").strip().lower()
    is_pm = "pm" in raw
    is_am = "am" in raw
    cleaned = raw.replace("am", "").replace("pm", "").replace(".", ":").strip()
    parts = cleaned.split(":")
    try:
        if len(parts) >= 2:
            h = int(parts[0].strip())
            m = int(parts[1].strip())
        elif len(parts) == 1:
            h = int(parts[0].strip())
            m = 0
        else:
            h, m = 5, 30

        if is_pm and h < 12:
            h += 12
        elif is_am and h == 12:
            h = 0

        h = max(0, min(23, h))
        m = max(0, min(59, m))
        norm = f"{h:02d}:{m:02d}"
        return h, m, norm
    except Exception:
        return 5, 30, "05:30"


def compute_next_schedule(sched_str: str, now: datetime = None, grace_seconds: int = 45) -> tuple[datetime, float, str, str]:
    """
    Calculates next trigger datetime, wait seconds, normalized "HH:MM", and human status.
    If the schedule time was within the last `grace_seconds` (e.g. operator saved current minute),
    fires in ~3 seconds rather than jumping 24 hours to tomorrow.
    """
    if now is None:
        now = datetime.now()
    target_h, target_m, norm_time = parse_schedule_time(sched_str)
    target = now.replace(hour=target_h, minute=target_m, second=0, microsecond=0)
    diff = (target - now).total_seconds()

    if -grace_seconds <= diff < 0:
        # Operator configured the current minute right now: trigger immediately in ~3s
        target = now + timedelta(seconds=3)
        wait_seconds = 3.0
        status = f"Scheduled for {norm_time} (firing in ~3 seconds)"
    elif diff < -grace_seconds:
        # Time has already passed today -> schedule for tomorrow
        target += timedelta(days=1)
        wait_seconds = (target - now).total_seconds()
        hours_rem = wait_seconds / 3600.0
        status = f"Scheduled for {norm_time} tomorrow (in ~{hours_rem:.1f} hours)"
    else:
        wait_seconds = max(0.5, diff)
        mins_rem = max(1, int(round(wait_seconds / 60.0)))
        if wait_seconds < 60:
            status = f"Scheduled for {norm_time} (in {int(wait_seconds)}s)"
        elif mins_rem < 60:
            status = f"Scheduled for {norm_time} (in ~{mins_rem} min{'s' if mins_rem != 1 else ''})"
        else:
            hours_rem = wait_seconds / 3600.0
            status = f"Scheduled for {norm_time} (in ~{hours_rem:.1f} hours)"

    return target, wait_seconds, norm_time, status


class MailerService:
    def __init__(self, config_path=None):
        self.config_path = config_path or CONFIG_FILE
        self.lock = threading.RLock()
        self._last_mtime = 0
        self.config = self._load_config()
        self.task = None
        self.schedule_event = None

    def _check_disk_updates(self):
        """Detect external edits to email_config.json on disk (e.g., from IDE or external script)."""
        try:
            if not self.config_path.exists():
                return
            mtime = self.config_path.stat().st_mtime
            if self._last_mtime > 0 and mtime > self._last_mtime:
                loaded = self._decode_config()
                with self.lock:
                    self.config.update(loaded)
                    self._last_mtime = mtime
                if self.schedule_event is not None:
                    self.schedule_event.set()
            else:
                self._last_mtime = mtime
        except Exception:
            pass

    def _load_config(self) -> dict:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        if self.config_path.exists():
            try:
                self._last_mtime = self.config_path.stat().st_mtime
                loaded = self._decode_config()
                merged = dict(DEFAULT_CONFIG)
                merged.update(loaded)
                if os.name == "nt":
                    self._save_config(merged)
                return merged
            except Exception:
                pass
        self._save_config(DEFAULT_CONFIG)
        return dict(DEFAULT_CONFIG)

    def _save_config(self, cfg: dict):
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=self.config_path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                persisted = dict(cfg)
                if os.name == "nt":
                    for key in SECRET_FIELDS:
                        persisted[key] = protect(persisted.get(key, ""))
                json.dump(persisted, handle, indent=2)
            os.replace(name, self.config_path)
        finally:
            Path(name).unlink(missing_ok=True)
        try:
            self._last_mtime = self.config_path.stat().st_mtime
        except Exception:
            pass

    def _decode_config(self):
        loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
        for key in SECRET_FIELDS:
            value = loaded.get(key, "")
            try:
                loaded[key] = unprotect(value)
            except (OSError, ValueError):
                # Keep inaccessible encrypted data intact until credentials are replaced.
                print("[Mailer] A saved credential must be re-entered for this Windows account.")
        return loaded

    def _mask_config(self, cfg: dict) -> dict:
        masked = dict(cfg)
        if masked.get("smtp_pass"):
            masked["has_smtp_pass"] = True
            masked["smtp_pass"] = "••••••••"
        else:
            masked["has_smtp_pass"] = False
        if masked.get("emailjs_private_key"):
            masked["emailjs_private_key"] = "••••••••"
        return masked

    def get_config(self) -> dict:
        self._check_disk_updates()
        with self.lock:
            return self._mask_config(self.config)

    def update_config(self, updates: dict) -> dict:
        with self.lock:
            # Don't overwrite password if masked
            updates = {key: value for key, value in updates.items()
                       if key in DEFAULT_CONFIG and key not in {"last_attempt_date", "last_sent_at", "last_status"}}
            for key in SECRET_FIELDS:
                if updates.get(key) == "••••••••":
                    updates.pop(key)

            # Normalize schedule time if provided
            if "schedule_time" in updates:
                _, _, norm_time = parse_schedule_time(updates["schedule_time"])
                updates["schedule_time"] = norm_time

            self.config.update(updates)

            # Immediately compute next scheduled status so API response has real-time feedback
            sched = self.config.get("schedule_time", "05:30")
            target_dt, _, norm_time, status_text = compute_next_schedule(sched)
            self.config["schedule_time"] = norm_time
            self.config["next_scheduled_at"] = target_dt.strftime("%Y-%m-%d %H:%M:%S")
            self.config["schedule_status"] = status_text

            self._save_config(self.config)
            result = self._mask_config(self.config)

        # Signal background scheduler to wake up immediately and adapt to new time
        if self.schedule_event is not None:
            try:
                self.schedule_event.set()
            except Exception:
                pass

        return result

    def can_reach_provider(self):
        """Check the configured mail endpoint before a scheduled send."""
        with self.lock:
            cfg = dict(self.config)
        endpoint = (cfg.get("smtp_host", "smtp.gmail.com"), int(cfg.get("smtp_port", 587)))
        if cfg.get("service") == "emailjs":
            endpoint = ("api.emailjs.com", 443)
        try:
            with socket.create_connection(endpoint, timeout=3):
                return True
        except OSError:
            return False

    def send_pdf_email(
        self,
        pdf_bytes: bytes,
        date_str: str,
        recipients: list[str] = None,
        custom_config: dict = None,
    ) -> tuple[bool, str]:
        """Dispatch the PDF report via SMTP or EmailJS."""
        cfg = custom_config or self.config
        recips = recipients or cfg.get("recipients", [])
        recips = [r.strip() for r in recips if r.strip()]

        if not recips:
            return False, "No recipient email addresses specified."

        service = cfg.get("service", "smtp").lower()

        if service == "smtp":
            return self._send_smtp(pdf_bytes, date_str, recips, cfg)
        elif service == "emailjs":
            return self._send_emailjs(pdf_bytes, date_str, recips, cfg)
        else:
            return False, f"Unknown email service: {service}"

    def _send_smtp(
        self, pdf_bytes: bytes, date_str: str, recipients: list[str], cfg: dict
    ) -> tuple[bool, str]:
        host = cfg.get("smtp_host", "smtp.gmail.com")
        port = int(cfg.get("smtp_port", 587))
        user = cfg.get("smtp_user", "").strip()
        pwd = cfg.get("smtp_pass", "").strip()
        if "gmail.com" in host.lower():
            pwd = pwd.replace(" ", "")
        use_tls = cfg.get("smtp_use_tls", True)

        if not user or not pwd or pwd.startswith(PREFIX):
            return (
                False,
                "SMTP username and password / App Password are required to send emails.",
            )

        msg = MIMEMultipart()
        msg["From"] = f"AI PPE Monitoring System <{user}>"
        msg["To"] = ", ".join(recipients)
        msg["Subject"] = f"Daily PPE Compliance Audit Report - {date_str}"

        body_text = (
            f"AI Based PPE Monitoring & Warning System\n"
            f"Daily Safety Compliance Audit Report\n\n"
            f"Audit Date: {date_str}\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Facility: Bekaert Manufacturing Plant & VIT Pune\n\n"
            f"Please find the attached PDF containing key safety metrics, equipment compliance rates, "
            f"hourly trends, and safety violation incidents.\n\n"
            f"---\n"
            f"Sent automatically by the AI PPE Monitoring Service."
        )
        msg.attach(MIMEText(body_text, "plain"))

        part = MIMEApplication(pdf_bytes, _subtype="pdf")
        filename = f"ppe-daily-report-{date_str}.pdf"
        part.add_header("Content-Disposition", "attachment", filename=filename)
        msg.attach(part)

        try:
            with smtplib.SMTP(host, port, timeout=20) as server:
                if use_tls:
                    server.starttls()
                server.login(user, pwd)
                server.send_message(msg)
            return True, f"Email sent successfully via SMTP to {len(recipients)} recipient(s)."
        except Exception as exc:
            return False, f"SMTP delivery failed: {exc}"

    def _send_emailjs(
        self, pdf_bytes: bytes, date_str: str, recipients: list[str], cfg: dict
    ) -> tuple[bool, str]:
        service_id = cfg.get("emailjs_service_id", "").strip()
        template_id = cfg.get("emailjs_template_id", "").strip()
        public_key = cfg.get("emailjs_public_key", "").strip()
        private_key = cfg.get("emailjs_private_key", "").strip()
        if private_key.startswith(PREFIX):
            return False, "Re-enter the EmailJS private key for this Windows account."

        if not service_id or not template_id or not public_key:
            return (
                False,
                "EmailJS Service ID, Template ID, and Public Key are required.",
            )

        # Base64 encode the PDF attachment for EmailJS REST API
        pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")

        payload = {
            "service_id": service_id,
            "template_id": template_id,
            "user_id": public_key,
            "template_params": {
                "to_email": ", ".join(recipients),
                "date": date_str,
                "subject": f"PPE Daily Compliance Report - {date_str}",
                "report_summary": f"Daily PPE inspection report for {date_str}.",
                "content": f"Automated shift report generated on {date_str}.",
            },
        }

        # EmailJS allows accessToken (private key) when called from backend
        if private_key:
            payload["accessToken"] = private_key

        # Attach PDF if template is configured for attachment
        payload["template_params"]["attachment"] = f"data:application/pdf;base64,{pdf_b64}"

        data = json.dumps(payload).encode("utf-8")
        req = Request(
            "https://api.emailjs.com/api/v1.0/email/send",
            data=data,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "PPE-Monitoring-System/2.0",
            },
        )

        try:
            with urlopen(req, timeout=30) as resp:
                if resp.status == 200:
                    return (
                        True,
                        f"Email sent successfully via EmailJS to {len(recipients)} recipient(s).",
                    )
                return False, f"EmailJS responded with HTTP {resp.status}"
        except HTTPError as err:
            err_msg = err.read().decode("utf-8", errors="replace")
            return False, f"EmailJS API Error ({err.code}): {err_msg}"
        except URLError as err:
            return False, f"Network error connecting to EmailJS: {err.reason}"
        except Exception as exc:
            return False, f"EmailJS dispatch failed: {exc}"


mailer_service = MailerService()


async def daily_scheduler_loop(audit_store, reporting_module):
    """Attempt daily delivery once at the configured local time, without catch-up."""
    if mailer_service.schedule_event is None:
        mailer_service.schedule_event = asyncio.Event()

    while True:
        try:
            cfg = mailer_service.get_config()
            now = datetime.now()
            target, wait_seconds, norm_time, status = compute_next_schedule(cfg.get("schedule_time", "05:30"), now)
            if cfg.get("last_attempt_date") == target.strftime("%Y-%m-%d"):
                target, wait_seconds, norm_time, status = compute_next_schedule(norm_time, now, grace_seconds=0)
                if target.date() == now.date():
                    target += timedelta(days=1)
                    wait_seconds = (target - now).total_seconds()
                    status = f"Scheduled for {norm_time} tomorrow"
            with mailer_service.lock:
                mailer_service.config.update(schedule_time=norm_time,
                    next_scheduled_at=target.strftime("%Y-%m-%d %H:%M:%S"), schedule_status=status)
                mailer_service._save_config(mailer_service.config)
            try:
                await asyncio.wait_for(mailer_service.schedule_event.wait(), timeout=wait_seconds)
                mailer_service.schedule_event.clear()
                continue
            except asyncio.TimeoutError:
                pass

            stamp = datetime.now()
            day = target.strftime("%Y-%m-%d")
            cfg = mailer_service.get_config()
            if cfg.get("last_attempt_date") == day:
                await asyncio.sleep(5)
                continue
            # Mark before making a network request to avoid duplicate sends after restart.
            with mailer_service.lock:
                mailer_service.config["last_attempt_date"] = day
                mailer_service.config["last_status"] = f"Attempted at {stamp:%Y-%m-%d %H:%M:%S}"
                mailer_service._save_config(mailer_service.config)
            ok = False
            if (stamp - target).total_seconds() > 45:
                outcome = "Skipped: scheduled time was missed"
            elif not cfg.get("enabled") or not cfg.get("recipients"):
                outcome = "Skipped: automatic email disabled or no recipients"
            elif not await asyncio.to_thread(mailer_service.can_reach_provider):
                outcome = "Skipped: email provider unavailable (offline)"
            else:
                hour, minute, _ = parse_schedule_time(norm_time)
                summary = await asyncio.to_thread(audit_store.get_rolling_24h_summary, hour, minute)
                pdf = await asyncio.to_thread(reporting_module.generate_daily_pdf, day, summary)
                ok, message = await asyncio.to_thread(mailer_service.send_pdf_email, pdf, day)
                outcome = "Delivered" if ok else f"Failed: {message}"
            with mailer_service.lock:
                if ok:
                    mailer_service.config["last_sent_at"] = stamp.strftime("%Y-%m-%d %H:%M:%S")
                mailer_service.config["last_status"] = f"{stamp:%Y-%m-%d %H:%M:%S} — {outcome}"
                mailer_service._save_config(mailer_service.config)
            print(f"[MailerScheduler] {outcome}")
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            print(f"[MailerScheduler] Unexpected error: {exc}")
            await asyncio.sleep(10)
