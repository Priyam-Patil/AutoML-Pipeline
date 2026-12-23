"""Conservative cleanup for old, inactive dashboard registry directories."""

from pathlib import Path
import shutil
import time
import uuid
from threading import Lock


_active_sessions: set[str] = set()
_active_lock = Lock()


def cleanup_old_sessions(root: Path, active_session: str, max_age_days: int = 30) -> int:
    if not root.exists():
        return 0
    removed = 0
    cutoff = time.time() - max_age_days * 86400
    for entry in root.iterdir():
        if entry.name == active_session or entry.is_symlink() or not entry.is_dir():
            continue
        try:
            uuid.UUID(hex=entry.name)
        except ValueError:
            continue
        marker = entry / "last_used"
        recent = marker.stat().st_mtime if marker.is_file() and not marker.is_symlink() else entry.stat().st_mtime
        if recent < cutoff:
            with _active_lock:
                if entry.name not in _active_sessions:
                    shutil.rmtree(entry)
                    removed += 1
    return removed


def touch_session(root: Path, session_id: str) -> None:
    uuid.UUID(hex=session_id)
    with _active_lock:
        folder = root / session_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "last_used").touch()
        _active_sessions.add(session_id)
