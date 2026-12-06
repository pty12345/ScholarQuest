"""Append-only, credential-redacted traces for logical planner/tool interactions."""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def jsonable(value: Any) -> Any:
    """Keep all fields returned by the SDK, including provider extension fields."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return jsonable(value.model_dump(mode="json"))
    if hasattr(value, "dict"):
        return jsonable(value.dict())
    if hasattr(value, "__dict__"):
        return jsonable(vars(value))
    return str(value)


class InteractionTrace:
    """One attempt, one UUID; retries append without erasing previous evidence.

    Each event is flushed before returning. Selector HTTP retries are nested in
    their selector_event; Planner SDK retries remain provider-internal. Late
    thread responses after query cancellation are marked. A trace I/O failure
    propagates rather than silently running without traces.
    """

    _sensitive_fields = {
        "apikey", "authorization", "proxyauthorization", "password", "secret",
        "accesstoken", "refreshtoken", "cookie", "setcookie", "xapikey",
    }
    _path_locks: dict[str, Any] = {}
    _path_locks_guard = threading.Lock()

    def __init__(self, path: str | Path, *, metadata: dict, secrets=()):
        self.path = Path(path)
        self.metadata = jsonable(metadata)
        self.attempt_id = uuid.uuid4().hex
        self._secrets = tuple(sorted({str(s) for s in secrets if s}, key=len, reverse=True))
        # A timed-out SDK thread can append after the next retry has started.
        # Serialize writers for the same path even across agent instances.
        with self._path_locks_guard:
            self._lock = self._path_locks.setdefault(str(self.path.resolve()), threading.RLock())
        self._sequence = 0
        self._ended = False

    def redact(self, value: Any) -> Any:
        value = jsonable(value)
        if isinstance(value, dict):
            return {
                key: "[REDACTED]" if re.sub(r"[^a-z]", "", key.lower()) in self._sensitive_fields
                else self.redact(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.redact(item) for item in value]
        if isinstance(value, str):
            for secret in self._secrets:
                value = value.replace(secret, "[REDACTED]")
            value = re.sub(r"\bsk-[A-Za-z0-9_-]{12,}\b", "[REDACTED]", value)
            return re.sub(r"(?i)(bearer\s+)[A-Za-z0-9_.-]+", r"\1[REDACTED]", value)
        return value

    def write(self, event: str, *, step_idx: int | None = None, **payload) -> None:
        with self._lock:
            self._sequence += 1
            record = {
                "trace_schema_version": 2,
                **self.metadata,
                "attempt_id": self.attempt_id,
                "sequence": self._sequence,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "event": event,
                "after_attempt_end": self._ended,
                **payload,
            }
            if step_idx is not None:
                record.update(step_idx=step_idx, round=step_idx + 1)
            serialized = json.dumps(self.redact(record), ensure_ascii=False, allow_nan=False) + "\n"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()

    def finish(self, status: str, **payload) -> None:
        with self._lock:
            self.write("attempt_finished", status=status, **payload)
            self._ended = True

    @property
    def ended(self) -> bool:
        with self._lock:
            return self._ended
