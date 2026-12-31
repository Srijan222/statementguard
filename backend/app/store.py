"""Thread-safe application session & artifact store with LRU/TTL eviction and metrics."""

from __future__ import annotations

import re
import shutil
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Optional

from app.config import settings
from app.schemas import AnalysisResponse

_SAFE_ID = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
MAX_SESSIONS = 200
TTL_SECONDS = 24 * 3600


@dataclass
class ApplicationRecord:
    application_id: str
    document_name: str
    file_bytes: bytes
    file_type: str  # "pdf" | "image"
    monthly_debt_service: Decimal
    preset_id: Optional[str] = None
    missing_gaps: list[dict] = field(default_factory=list)
    chase_history: list[str] = field(default_factory=list)
    stip_uploads: int = 0
    latest_response: Optional[AnalysisResponse] = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class ApplicationStore:
    def __init__(self, max_sessions: int = MAX_SESSIONS, ttl_seconds: int = TTL_SECONDS) -> None:
        self._lock = threading.Lock()
        self._records: OrderedDict[str, tuple[ApplicationRecord, float]] = OrderedDict()
        self._max_sessions = max_sessions
        self._ttl_seconds = ttl_seconds
        self._started_at = time.time()
        self.total_analyses = 0
        self.total_stip_resumes = 0
        self.total_errors = 0
        self._latency_sum_ms = 0
        settings.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def _check_id(self, application_id: str) -> str:
        if not _SAFE_ID.match(application_id):
            raise ValueError(f"Invalid application_id: {application_id!r}")
        return application_id

    def _evict_locked(self, now: float) -> None:
        # 1) Drop expired TTL records and clean their disk artifacts
        expired = [k for k, (_, ts) in self._records.items() if (now - ts) > self._ttl_seconds]
        for k in expired:
            self._records.pop(k, None)
            shutil.rmtree(settings.artifacts_dir / k, ignore_errors=True)
        # 2) Enforce LRU cap
        while len(self._records) > self._max_sessions:
            old_k, _ = self._records.popitem(last=False)
            shutil.rmtree(settings.artifacts_dir / old_k, ignore_errors=True)

    def record_analysis(self, latency_ms: int, is_stip: bool = False) -> None:
        with self._lock:
            self.total_analyses += 1
            if is_stip:
                self.total_stip_resumes += 1
            self._latency_sum_ms += max(0, int(latency_ms))

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def metrics_snapshot(self) -> dict:
        with self._lock:
            now = time.time()
            self._evict_locked(now)
            return {
                "uptime_seconds": int(now - self._started_at),
                "active_sessions": len(self._records),
                "max_sessions": self._max_sessions,
                "ttl_seconds": self._ttl_seconds,
                "total_analyses": self.total_analyses,
                "total_stip_resumes": self.total_stip_resumes,
                "total_errors": self.total_errors,
                "avg_latency_ms": round(self._latency_sum_ms / max(self.total_analyses, 1), 1),
            }

    def artifact_dir(self, application_id: str) -> Path:
        aid = self._check_id(application_id)
        d = settings.artifacts_dir / aid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def reset_artifacts(self, application_id: str) -> Path:
        aid = self._check_id(application_id)
        d = settings.artifacts_dir / aid
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, record: ApplicationRecord) -> None:
        aid = self._check_id(record.application_id)
        now = time.time()
        record.updated_at = datetime.now(timezone.utc)
        with self._lock:
            self._records[aid] = (record, now)
            self._records.move_to_end(aid)
            self._evict_locked(now)

    def get(self, application_id: str) -> Optional[ApplicationRecord]:
        if not _SAFE_ID.match(application_id):
            return None
        with self._lock:
            item = self._records.get(application_id)
            if item is None:
                return None
            rec, ts = item
            if (time.time() - ts) > self._ttl_seconds:
                self._records.pop(application_id, None)
                shutil.rmtree(settings.artifacts_dir / application_id, ignore_errors=True)
                return None
            self._records.move_to_end(application_id)
            return rec

    def resolve_artifact(self, application_id: str, filename: str) -> Optional[Path]:
        if not _SAFE_ID.match(application_id):
            return None
        if "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
            return None
        p = (settings.artifacts_dir / application_id / filename).resolve()
        root = (settings.artifacts_dir / application_id).resolve()
        if not str(p).startswith(str(root)):
            return None
        return p if p.is_file() else None


store = ApplicationStore()
